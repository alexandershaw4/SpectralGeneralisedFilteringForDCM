function out = sgf_run(Sy, Hz, M, Pri, opts)
%SGF_RUN  Spectral Generalised Filtering (parameters-only, frequency domain).

if ~isfield(opts,'nsteps'),    opts.nsteps = 512;   end
if ~isfield(opts,'dt_flow'),   opts.dt_flow = 1e-2; end
if ~isfield(opts,'lam_y'),     opts.lam_y = 1.0;    end
if ~isfield(opts,'beta_sched'),opts.beta_sched = [];end
if ~isfield(opts,'verbose'),   opts.verbose = false;end
if ~isfield(opts,'pack_mode'), opts.pack_mode = 'auto'; end

F = numel(Hz);
ntheta = M.ntheta;

if ~isfield(Pri,'theta0') || isempty(Pri.theta0), Pri.theta0 = zeros(ntheta,1); end
if ~isfield(Pri,'Pi_theta') || isempty(Pri.Pi_theta), Pri.Pi_theta = 1e-4*eye(ntheta); end

[yvec, pack] = sgf_observation_to_vec(Sy, opts.pack_mode);

if isfield(opts,'Wfreq') && ~isempty(opts.Wfreq)
    Wf = opts.Wfreq(:);
    if numel(Wf) ~= F, error('Wfreq must have F elements'); end
    rep = numel(yvec)/F;
    W = repmat(Wf, rep, 1);
else
    W = ones(size(yvec));
end
Pi_y_base = diag(opts.lam_y * W);

if isempty(opts.beta_sched), betas = 1; else, betas = opts.beta_sched(:)'; end

th = Pri.theta0(:);

if isfield(M,'dSdtheta') && isa(M.dSdtheta,'function_handle')
    dSdth_fun = M.dSdtheta;
else
    dSdth_fun = @(theta,Hz) sgf_numjacobian(@(z) sgf_model_vec(M, z, Hz, pack), theta, 1e-20);
end

traj.theta = zeros(ntheta, numel(betas)*opts.nsteps);
krec = 0;
for beta = betas
    Pi_y = beta * Pi_y_base;
    for k = 1:opts.nsteps
        Smod = sgf_model_vec(M, th, Hz, pack);
        J = dSdth_fun(th, Hz);

        e = yvec - Smod;
        dFdth = - J' * (Pi_y * e) + Pri.Pi_theta * (th - Pri.theta0);

        th = th - opts.dt_flow * dFdth;

        krec = krec + 1;
        traj.theta(:,krec) = th;

        if opts.verbose && mod(k,50)==0
            % Current model fit
            Smod = M.S(th, Hz);
            subplot(2,1,1)
            plot(Hz, log(Sy), '.', Hz, log(Smod), '-');
            xlabel('Hz'); ylabel('log PSD');
            title(sprintf('Iter %d β=%.2f',k,beta));
            drawnow;

            % Parameter trace
            subplot(2,1,2)
            plot(exp(traj.theta(1,1:krec)), 'r'); hold on;
            plot(exp(traj.theta(2,1:krec)), 'g');
            plot(exp(traj.theta(3,1:krec)), 'b');
            plot(exp(traj.theta(4,1:krec)), 'k');
            legend('a','f0','b','c'); hold off;
            drawnow;
        end

    end
    if opts.verbose
        fprintf('[SGF] beta=%.3f, iter=%d: |grad|=%.3e\n', beta, k, norm(dFdth));
    end
end

out.theta = th;
out.traj  = traj;
out.Pi_y  = Pi_y;
out.pack  = pack;
end
