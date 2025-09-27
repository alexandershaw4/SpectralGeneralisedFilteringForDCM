function J = fd_J(fun, th, h)
    th = th(:); n = numel(th); f0 = fun(th); m = numel(f0);
    J  = zeros(m,n);
    for j=1:n
        tj1 = th; tj2 = th; tj1(j)=tj1(j)+h; tj2(j)=tj2(j)-h;
        J(:,j) = (fun(tj1)-fun(tj2))/(2*h);
    end
end