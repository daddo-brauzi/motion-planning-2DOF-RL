function [L1, L2, obs] = setup_environment()
% SETUP_ENVIRONMENT  Link lengths and circular obstacles of the 2-DOF arm task.
%   Defined once here, so that training and animation scripts always use
%   exactly the same environment.

% link lengths
L1 = 3;
L2 = 5;

% circular obstacles: center [x y] and radius
obs(1).center = [-3 -2];  obs(1).radius = 2;
obs(2).center = [ 8 -4];  obs(2).radius = 3;
obs(3).center = [ 8  4];  obs(3).radius = 4;
obs(4).center = [ 2  6];  obs(4).radius = 2;
obs(5).center = [-2  6];  obs(5).radius = 2;
obs(6).center = [-6  5];  obs(6).radius = 2;
end
