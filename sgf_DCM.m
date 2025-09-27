function [theta_active, P_hat, S_fit, out] = sgf_DCM(DCM, user_opts)
% Spectral Generalised Filtering (parameters-only at the moment)
%
% Usage:
%   [theta_active, P_hat, S_fit, out] = sgf_dropin_from_DCM(DCM);
%   [theta_active, P_hat, S_fit, out] = sgf_dropin_from_DCM(DCM, user_opts);
%
% Requirements:
%   - DCM.M.IS : your Laplace/transfer-function predictor (e.g., Alex_LaplaceTFwD)
%   - DCM.xY.Hz, DCM.xY.y{1} : frequencies and observed spectrum to fit
%   - SPM helpers: spm_vec, spm_unvec, spm_diag
%
% AS2025

% 0) Frequencies/data (+ optional band mask)
% -------------------------------------------------------------------------
Hz_full = DCM.xY.Hz(:);
Sy_full = DCM.xY.y{1};
if any(Sy_full(:) <= 0)
    Sy_full = max(Sy_full, eps); % ensure positivity for log-PSD mode
end

% Optional: drop DC / ultra-low bins that cause TF singularities
mask = Hz_full > 0.25; % edit if desired
Hz = Hz_full(mask);
Sy = Sy_full(mask,:);

% 1) Active-parameter mask from pC
% -------------------------------------------------------------------------
pE   = DCM.M.pE;
pC   = DCM.M.pC;
Evec = spm_vec(pE);
Cvec = spm_vec(pC);               % variances if pC is diagonal
thr  = 1e-12;                     % treat tiny vars as fixed
active_ix = find(isfinite(Cvec) & (Cvec > thr));
na   = numel(active_ix);

% 2) Priors over active parameters only
% -------------------------------------------------------------------------
Pri.theta0 = Evec(active_ix);
% Build precision for active subspace (handle diagonal or full cov gracefully)
if numel(Cvec) == numel(Evec) && isequal(nnz(Cvec==0)+nnz(Cvec>0), numel(Cvec))
    % pC was diagonal (usual): precision = 1/var
    Pri.Pi_theta = diag(1 ./ max(Cvec(active_ix), 1e-12));
else
    % pC may be a full covariance: extract active submatrix
    Cfull = spm_vec(spm_unvec(Cvec, pC)); % ensure struct->vec->struct consistency
    Cmat  = full(spm_diag(spm_vec(pC)));  % best-effort diag; adjust if you truly have off-diagonals
    Csub  = Cmat(active_ix, active_ix);
    Pri.Pi_theta = pinv(Csub + 1e-8*eye(na));
end

% 3) Model M: parameterised spectral predictor using only active θ
% -------------------------------------------------------------------------
M            = struct();
M.ntheta     = na;
M.S          = @(theta_a,Hz_) local_predict_spectra_active(theta_a, Hz_, DCM, active_ix, Evec);

% Prefer finite-difference Jacobian (avoids complex numbers in TF)
h_fd         = 1e-4;
M.dSdtheta   = @(theta_a,Hz_) fd_J(@(th) M.S(th,Hz_), theta_a, h_fd);

% 4) Options (merge user overrides)
% -------------------------------------------------------------------------
opts = struct();
opts.pack_mode  = [];%'logpsd';             % spectra as log-PSD
opts.Wfreq      = ones(numel(Hz),1);    % frequency weights
opts.lam_y      = 10;                   % observation precision scale
opts.beta_sched = [0.05 0.1 0.2 0.5 1]; % gentle anneal helps stability
opts.nsteps     = 800;
opts.dt_flow    = 1e-3;
opts.verbose    = true;

% Online plotting callback (set to [] to disable)
opts.plotfun = @(theta,Hz_,Sy_,M_,k,beta) default_plotfun(theta,Hz_,Sy_,M_,k,beta);

if nargin > 1 && ~isempty(user_opts)
    fn = fieldnames(user_opts);
    for i=1:numel(fn), opts.(fn{i}) = user_opts.(fn{i}); end
end

% 5) Run SGF (parameter flows in spectral space)
% -------------------------------------------------------------------------
out        = sgf_run_with_plot(Sy, Hz, M, Pri, opts);
theta_a    = out.theta;             % active-only
theta_active = theta_a;

% Map back to full θ and struct P_hat
theta_full               = Evec;
theta_full(active_ix)    = theta_a;
P_hat                    = spm_unvec(theta_full, DCM.M.pE);

% Fitted spectrum on the full mask (same shape as Sy)
S_fit = M.S(theta_a, Hz);


% Nested helpers
% -------------------------------------------------------------------------
function S = local_predict_spectra_active(theta_a, Hz_, DCM_, active_ix_, Evec0_)
    % Embed active params into full vector
    vec = Evec0_;
    vec(active_ix_) = theta_a;
    P   = spm_unvec(vec, DCM_.M.pE);

    % Local model copy and frequency grid
    Mloc     = DCM_.M;
    Mloc.Hz  = Hz_(:)';

    % Stabilisers your TF can read (guard near-singular solves)
    if ~isfield(Mloc,'s_jitter'), Mloc.s_jitter = 2*pi*1e-3; end
    if ~isfield(Mloc,'ridge'),    Mloc.ridge    = 1e-6;      end

    % Call your Laplace/TF predictor
    yhat = feval(Mloc.IS, P, Mloc, []);

    % Extract to match data shape
    if isstruct(yhat) && isfield(yhat,'y') && ~isempty(yhat.y)
        S = yhat.y{1};
    elseif iscell(yhat)
        S = yhat{1};
    else
        S = yhat;
    end
    S = real(S);
    S = max(S, eps);                   % safe for logpsd
    S = reshape(S, size(Sy));          % match observed shape on masked Hz
end

function J = fd_J_parfor(fun, th, h)
% Central-difference Jacobian with parallel columns.
% fun : @(theta) returns column vector f(theta)
% th  : parameter vector
% h   : stepsize (scalar or per-parameter vector)

    th = th(:); 
    n  = numel(th);
    f0 = fun(th);                 % just to get output size
    m  = numel(f0);
    J  = zeros(m,n);

    if isscalar(h), h = repmat(h, n, 1); else, h = h(:); end

    parfor j = 1:n
        t1 = th; t2 = th;
        hj = h(j);
        t1(j) = t1(j) + hj;
        t2(j) = t2(j) - hj;
        fj1 = fun(t1);
        fj2 = fun(t2);
        J(:,j) = (fj1 - fj2) / (2*hj);
    end
end


function sgf = sgf_run_with_plot(Sy_in, Hz_in, M_in, Pri_in, opts_in)
    % Minimal SGF (parameter-only) with online plotting callback.
    if ~isfield(opts_in,'nsteps'),     opts_in.nsteps = 512; end
    if ~isfield(opts_in,'dt_flow'),    opts_in.dt_flow = 1e-2; end
    if ~isfield(opts_in,'lam_y'),      opts_in.lam_y = 1.0; end
    if ~isfield(opts_in,'beta_sched') || isempty(opts_in.beta_sched), betas = 1;
    else, betas = opts_in.beta_sched(:)'; end
    if ~isfield(opts_in,'pack_mode'),  opts_in.pack_mode = 'logpsd'; end
    if ~isfield(opts_in,'Wfreq'),      opts_in.Wfreq = ones(numel(Hz_in),1); end
    if ~isfield(opts_in,'verbose'),    opts_in.verbose = false; end
    if ~isfield(opts_in,'plotfun'),    opts_in.plotfun = []; end

    [yvec, pack] = pack_obs(Sy_in, opts_in.pack_mode);
    F = numel(Hz_in);
    rep = numel(yvec)/F;
    W  = repmat(opts_in.Wfreq(:), rep, 1);
    Pi_y_base = diag(opts_in.lam_y * W);

    th = Pri_in.theta0(:);
    traj.theta = zeros(numel(th), numel(betas)*opts_in.nsteps);
    krec = 0;

    for beta = betas
        Pi_y = beta * Pi_y_base;
        for k = 1:opts_in.nsteps
            Smod = model_vec(M_in, th, Hz_in, pack);
            J    = M_in.dSdtheta(th, Hz_in);

            e    = yvec - Smod;
            dF   = - J' * (Pi_y * e) + Pri_in.Pi_theta * (th - Pri_in.theta0);

            th   = th - opts_in.dt_flow * dF;

            krec = krec + 1;
            traj.theta(:,krec) = th;

            % Online plot hook
            if ~isempty(opts_in.plotfun) ;%&& mod(k,5)==0
                try
                    opts_in.plotfun(th, Hz_in, Sy_in, M_in, k, beta);
                catch 
                    if opts_in.verbose
                        %warning('Plotfun error: %s', plotErr.message);
                        fprintf('Plot failed\n');
                    end
                end
            end
        end
        if opts_in.verbose
            fprintf('[SGF] beta=%.3f, iter=%d: |grad|=%.3e\n', beta, k, norm(dF));
        end
    end

    sgf.theta = th;
    sgf.traj  = traj;
    sgf.Pi_y  = Pi_y;
    sgf.pack  = pack;

    % pack helpers
    function [vec, pk] = pack_obs(Sy0, mode)
        if strcmpi(mode,'logpsd')
            vec = log(Sy0(:));
        else
            vec = real(Sy0(:));
        end
        pk.mode  = mode;
        pk.shape = size(Sy0);
    end
    function v = model_vec(M0, theta0, Hz0, pk)
        S = M0.S(theta0, Hz0);
        if strcmpi(pk.mode,'logpsd'), v = log(S(:)); else, v = real(S(:)); end
    end
end

function default_plotfun(theta,Hz,Sy,M,k,beta)
    persistent hFig
    if isempty(hFig) || ~isvalid(hFig)
        hFig = figure('Name','SGF online','Color','w');
    end
    Smod = M.S(theta, Hz);
    %if any(Sy(:) <= 0) || any(Smod(:) <= 0)
        topy = Sy; topm = Smod; ylab = 'PSD';
    %else
    %    topy = log(Sy); topm = log(Smod); ylab = 'log PSD';
    %end
    clf(hFig);
    subplot(2,1,1);
    plot(Hz, topy, '.', Hz, topm, '-'); xlim([Hz(1) Hz(end)]);
    ylabel(ylab); title(sprintf('SGF fit  (β=%.2f, k=%d)', beta, k));
    subplot(2,1,2);
    plot(theta,'-o'); xlabel('param index'); ylabel('\theta (active)'); grid on;
    set(findall(gcf,'-property','FontSize'),'FontSize',18)
    drawnow;
end

end
