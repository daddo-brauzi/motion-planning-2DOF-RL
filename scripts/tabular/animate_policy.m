%% animate_policy.m
% Animates the greedy policy learned by one of the tabular algorithms,
% loading the saved results (no retraining), and optionally exports a GIF.

close all
clear
clc

%% Settings
alg     = 'Qp';    % 'Qp' (Dyna-Q+), 'Sl' (SARSA(lambda)), 'DQ' (Double Q-learning)
saveGif = false;   % true -> writes <repo>/media/animation_<alg>.gif
dt      = 0.25;    % seconds per step in the animation

%% Paths
thisDir    = fileparts(mfilename('fullpath'));
addpath(fullfile(thisDir, '..', 'common'))
repoRoot   = fullfile(thisDir, '..', '..');
resultsDir = fullfile(repoRoot, 'results');
gifFile    = fullfile(repoRoot, 'media', ['animation_' alg '.gif']);

%% Environment (same as train_tabular.m)
[L1, L2, obs] = setup_environment();
N = 32;                                            % grid N x N on the joint space
s0 = sub2ind([N,N], (3/2*pi)/(2*pi/N), N);         % start: arm pointing down
sd = sub2ind([N,N], (3/4*pi)/(2*pi/N), (pi/2)/(2*pi/N));
f  = direct_kin(sd, L1, L2, N);
EE_d = f(3:4);                                     % goal for the end effector

%% Greedy policy
data   = load(fullfile(resultsDir, [alg '.mat']));
policy = double(data.(['pi_' alg]));               % saved as integers: convert before use

%% Figure (dedicated window, every call names its target)
fig = figure('Name', ['Greedy policy - ' alg], 'NumberTitle', 'off', ...
             'WindowStyle', 'normal', 'Color', 'w', 'Position', [100 100 480 440]);
ax = axes(fig);
hold(ax, 'on'); axis(ax, 'equal'); grid(ax, 'on')
xlim(ax, [-9 12.5]); ylim(ax, [-9 8.5])
xlabel(ax, 'x'); ylabel(ax, 'y')

th = linspace(0, 2*pi, 100);
% reachable workspace: annulus |L1-L2| <= r <= L1+L2
fill(ax, (L1+L2)*cos(th), (L1+L2)*sin(th), 'b', 'FaceAlpha', 0.08, 'EdgeColor', [0.6 0.6 0.8]);
fill(ax, abs(L1-L2)*cos(th), abs(L1-L2)*sin(th), 'w', 'EdgeColor', [0.6 0.6 0.8]);
% obstacles
for i = 1:numel(obs)
    fill(ax, obs(i).center(1) + obs(i).radius*cos(th), ...
             obs(i).center(2) + obs(i).radius*sin(th), 'g', 'FaceAlpha', 0.5);
end
% goal
plot(ax, EE_d(1), EE_d(2), 'kp', 'MarkerSize', 14, 'MarkerFaceColor', 'y');

%% Roll-out
maxSteps = 200;                    % safety stop if the greedy policy loops
s = s0; isTerminal = 0; step = 0;
trail = f(3:4)*nan;                % end-effector trail
p = direct_kin(s, L1, L2, N);
trail(:,1) = p(3:4);
hTrail = plot(ax, trail(1,:), trail(2,:), 'b:', 'LineWidth', 1.2);
h = drawArm(ax, p);
ttl = title(ax, sprintf('%s - step %d', alg, step));
writeFrame(fig, gifFile, saveGif, true, 1.0);   % hold the first frame for 1 s

while ~isTerminal && step < maxSteps
    step = step + 1;
    [s, ~, isTerminal] = kinematics_step(s, policy(s), N, L1, L2, obs, s0, EE_d);
    p = direct_kin(s, L1, L2, N);
    trail(:,end+1) = p(3:4); %#ok<SAGROW>
    set(hTrail, 'XData', trail(1,:), 'YData', trail(2,:))
    delete(h); h = drawArm(ax, p);
    ttl.String = sprintf('%s - step %d', alg, step);
    drawnow
    if isTerminal, hold_t = 2; else, hold_t = dt; end   % pause on the last frame
    writeFrame(fig, gifFile, saveGif, false, hold_t);
end

if isTerminal
    fprintf('Goal reached in %d steps.\n', step);
else
    fprintf('Goal NOT reached within %d steps (the greedy policy loops).\n', maxSteps);
end
if saveGif, fprintf('GIF saved to %s\n', gifFile); end

%% Local functions
function h = drawArm(ax, p)
% two links (red, blue) and three joints
h = [plot(ax, [0 p(1)], [0 p(2)], 'r', 'LineWidth', 3), ...
     plot(ax, [p(1) p(3)], [p(2) p(4)], 'b', 'LineWidth', 3), ...
     plot(ax, 0, 0, 'ko', 'MarkerSize', 7, 'MarkerFaceColor', 'k'), ...
     plot(ax, p(1), p(2), 'ro', 'MarkerSize', 7, 'MarkerFaceColor', 'r'), ...
     plot(ax, p(3), p(4), 'bo', 'MarkerSize', 7, 'MarkerFaceColor', 'b')];
end

function writeFrame(fig, gifFile, saveGif, isFirst, delay)
% append the current figure to the GIF, or just wait when not saving
if ~saveGif
    pause(delay); return
end
[img, cmap] = rgb2ind(frame2im(getframe(fig)), 64);
if isFirst
    imwrite(img, cmap, gifFile, 'gif', 'LoopCount', Inf, 'DelayTime', delay);
else
    imwrite(img, cmap, gifFile, 'gif', 'WriteMode', 'append', 'DelayTime', delay);
end
end
