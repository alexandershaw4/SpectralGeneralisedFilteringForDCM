function Svec = sgf_model_vec(M, theta, Hz, pack)
S = M.S(theta, Hz);
switch lower(pack.mode)
    case 'logpsd'
        Svec = log(S(:));
    case 'realvec'
        Svec = real(S(:));
    otherwise
        error('Unknown pack.mode: %s', pack.mode);
end
end
