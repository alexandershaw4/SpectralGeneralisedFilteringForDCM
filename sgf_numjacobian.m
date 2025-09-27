function J = sgf_numjacobian(fun, x, epsc)
if nargin < 3 || isempty(epsc), epsc = 1e-20; end
x = x(:); n = numel(x);
f0 = fun(x); m = numel(f0);
J = zeros(m,n);
for j = 1:n
    xr = x; xr(j) = xr(j) + 1i*epsc;
    fj = fun(xr);
    J(:,j) = imag(fj)/epsc;
end
end
