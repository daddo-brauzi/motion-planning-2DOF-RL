% OBSTACLES_COLLISION  True if one of the two links intersects a circular obstacle.
%   p   = [x1; y1; x2; y2] joint positions (elbow, end effector)
%   obs = struct array with fields center [x y] and radius
%
% A first version solved the circle-segment intersection symbolically with
% solve(): correct, but it was the bottleneck of training. This version uses
% the closed-form distance between a point and a segment (vector operations only).
function coll = obstacles_collision(p,obs)
    coll = 0;
    p0 = [0 0];
    p1 = [p(1) p(2)];
    p2 = [p(3) p(4)];
    for i = 1:length(obs)
        % distance obstacle center - link 1
        d1 = dist_point_segment(obs(i).center, p0, p1);
        % distance obstacle center - link 2
        d2 = dist_point_segment(obs(i).center, p1, p2);

        if d1 < obs(i).radius || d2 < obs(i).radius
            coll = 1;
            return   % exit if collision
        end
    end
end

function d = dist_point_segment(p, a, b)
% distance from point p to the segment with end points a, b
    ab = b - a;
    ap = p - a;
    t  = dot(ap, ab) / dot(ab, ab);
    % dot is more robust to dimensions of arrays
    t  = max(0, min(1, t)); % clamp: closest point must lie on the segment 
    closest = a + t*ab;
    d = norm(p - closest);
end