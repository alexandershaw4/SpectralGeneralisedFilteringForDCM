function sgf_demo()
Hz = (1:0.25:90)'; F = numel(Hz);
theta_true = [log(1.2); log(10); log(4); log(0.01)];
Strue = demo_psd(theta_true, Hz);
Sy = Strue .* exp(0.05*randn(size(Strue)));

M.ntheta = 4;
M.S = @(th,Hz) demo_psd(th,Hz);

Pri.theta0 = [log(0.8); log(8); log(6); log(0.02)];
Pri.Pi_theta = diag([1, 1, 1, 1])*1e-2;

opts.nsteps = 800; opts.dt_flow = 5e-3; opts.lam_y = 10.0;
opts.Wfreq = ones(F,1);
opts.beta_sched = [0.2 0.5 1]; opts.verbose = true; opts.pack_mode = 'logpsd';

out = sgf_run(Sy, Hz, M, Pri, opts);

fprintf('True theta:  %s\n', mat2str(theta_true,3));
fprintf('Est.  theta: %s\n', mat2str(out.theta,3));

figure; 
subplot(2,1,1);
plot(Hz, log(Sy), '.', Hz, log(M.S(out.theta,Hz)), '-');
xlabel('Hz'); ylabel('log PSD'); legend('data','model'); title('Spectral GF fit')

subplot(2,1,2);
plot(exp(out.traj.theta(1,:))); hold on;
plot(exp(out.traj.theta(2,:)));
plot(exp(out.traj.theta(3,:)));
plot(exp(out.traj.theta(4,:)));
legend('a','f0','b','c'); xlabel('iter'); ylabel('param (exp units)');
title('Parameter trajectories')
end

function S = demo_psd(th, f)
a = exp(th(1)); f0 = exp(th(2)); b = exp(th(3)); c = exp(th(4));
S = a ./ (((f0.^2 - f.^2).^2) + (b.*f).^2) + c;
end
