function [yvec, pack] = sgf_observation_to_vec(Sy, mode)
if nargin < 2 || isempty(mode), mode = 'auto'; end
if strcmpi(mode,'auto')
    if isreal(Sy) && all(Sy(:) > 0)
        mode = 'logpsd';
    else
        mode = 'realvec';
    end
end
switch lower(mode)
    case 'logpsd'
        yvec = log(Sy(:));
    case 'realvec'
        yvec = real(Sy(:));
    otherwise
        error('Unknown pack mode: %s', mode);
end
pack.mode = mode;
pack.shape = size(Sy);
end
