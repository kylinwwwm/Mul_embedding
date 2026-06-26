clc; clear;
%% Load and preprocess data
data = readmatrix('chua_data.csv');
[n, k] = size(data);
fprintf('Data loaded: %d time points, %d variables\n', n, k);
data = zscore(data);
% fprintf('Data standardized (zero mean, unit variance)\n');
corr_matrix = corr(data);
% disp('Data correlation matrix:');
% disp(corr_matrix);
%% Set parameters
max_tau = min(100, floor(n/10));
max_m = k + 10;
R_thresh = 10;
A_thresh = 2;
fnn_threshold = 0.01;
% fprintf('Parameters set: max_tau=%d, max_m=%d, R_thresh=%.1f, FNN threshold=%.4f\n', ...
% max_tau, max_m, R_thresh, fnn_threshold);
%% Initialize embedding
mean_corr = mean(abs(corr_matrix - eye(k)), 2);
[~, sorted_vars] = sort(mean_corr, 'ascend');
num_initial_vars = min(4, k);
initial_vars = sorted_vars(1:num_initial_vars);
var_list = initial_vars;
delay_list = zeros(1, num_initial_vars);
fprintf('Initial embedding: %d variables (low correlation variables: %s)\n', ...
        num_initial_vars, mat2str(initial_vars));
max_delay = 0;
embedding = data((end-max_delay-n+1):end, initial_vars);
[n_rows, k_init] = size(embedding);
MI_values_all = cell(1, max_m - k_init);
fnn_list = [];
%% Embedding loop
used_var_tau_pairs = [];
used_mask = false(k, max_tau);
for d = 1:(max_m - k_init)
    min_MI = inf;
    best_tau = 0;
    best_var = 0;
    MI_values = zeros(k, max_tau);
% Compute mutual information
    current_rows = size(embedding, 1);
for var = 1:k
for tau = 1:max_tau
if ~used_mask(var, tau)
                max_rows = size(data, 1) - tau;
                n_rows = min(current_rows, max_rows);
if n_rows <= 0
                    MI_values(var, tau) = NaN;
continue;
end
                start_idx = current_rows - n_rows + 1;
                T_m = embedding(end - n_rows + 1:end, :);
                ref_signal = mean(T_m, 2);
                candidate_signal = data(end - n_rows - tau + 1:end - tau, var);
                MI_values(var, tau) = compute_mi(ref_signal, candidate_signal);
else
                MI_values(var, tau) = NaN;
end
end
end
% Smooth MI values
for var = 1:k
if ~all(isnan(MI_values(var, :)))
            MI_values(var, :) = smoothdata(MI_values(var, :), 'movmean', 5, 'omitnan');
end
end
% Find first local minimum
    local_min_MI = [];
    local_min_tau = [];
for var = 1:k
        [min_MI, min_tau] = find_first_local_minimum(MI_values(var, :));
        local_min_MI = [local_min_MI, min_MI];
        local_min_tau = [local_min_tau, min_tau];
end
% Select variable and tau with minimum MI
    valid_candidates = find(~isnan(local_min_MI) & local_min_MI < inf);
if isempty(valid_candidates)
        fprintf('No valid variable-delay pairs, stopping embedding\n');
        MI_values_all{d} = MI_values;
break;
end
    min_MI_candidates = find(local_min_MI == min(local_min_MI(valid_candidates)));
if length(min_MI_candidates) > 1
        [~, best_idx] = min(local_min_tau(min_MI_candidates));
        best_var = min_MI_candidates(best_idx);
        best_tau = local_min_tau(best_var);
else
        [min_MI, best_idx] = min(local_min_MI(valid_candidates));
        best_var = valid_candidates(best_idx);
        best_tau = local_min_tau(best_var);
end
% Record used (variable, tau) pair
    used_var_tau_pairs = [used_var_tau_pairs; [best_var, best_tau]];
    used_mask(best_var, best_tau) = true;
    MI_values_all{d} = MI_values;
% Construct T_m1
    max_rows = size(data, 1) - best_tau;
    current_rows = size(embedding, 1);
    n_rows = min(current_rows - best_tau, max_rows);
if n_rows <= 0
        fprintf('Warning: Due to large delay %d, available rows %d <= 0, stopping embedding\n', ...
                best_tau, n_rows);
break;
end
    T_m = embedding(end - n_rows + 1:end, :);
    new_col = data(end - n_rows - best_tau + 1:end - best_tau, best_var);
    T_m1 = [T_m, new_col];
% Compute FNN
if size(T_m, 2) == 1 && best_var == initial_vars(1)
        fnn = 1;
else
        fnn = compute_fnn(T_m, T_m1, R_thresh, A_thresh, data);
end
    fprintf('Embedding %d: variable=%d, tau=%d, FNN=%.4f (T_m dimension=%d)\n', ...
            d, best_var, best_tau, fnn, size(T_m,2));
    fnn_list(end+1) = fnn;
% Check FNN stopping condition
if fnn < fnn_threshold
        fprintf('FNN value %.4f below threshold %.4f, discarding current variable-delay pair, stopping embedding\n', ...
                fnn, fnn_threshold);
        used_var_tau_pairs(end, :) = [];
        used_mask(best_var, best_tau) = false;
break;
end
% Update embedding
    embedding = T_m1;
    delay_list(end+1) = best_tau;
    var_list(end+1) = best_var;
if size(embedding, 2) >= max_m
        fprintf('Reached maximum embedding dimension %d, stopping embedding\n', max_m);
break;
end
end
%% Plot mutual information vs. time delay
if ~isempty(MI_values_all)
    valid_indices = find(~cellfun(@isempty, MI_values_all));
    num_plots = length(valid_indices);
    figure('Name', 'Mutual Information vs. Time Delay for Each Embedding', ...
'Position', [100, 100, 800, 600], ... % Fixed size: 800x600 pixels
'Color', 'white');
    colors = [0.4 0.6 0.7; 0.7 0.4 0.5; 0.5 0.7 0.4; 0.6 0.5 0.7; 0.7 0.6 0.4];
for idx = 1:num_plots
        subplot(num_plots, 1, idx);
        MI_values = MI_values_all{valid_indices(idx)};
        hold on;
for var = 1:k
            plot_data = MI_values(var, :);
if all(isnan(plot_data))
continue;
end
            plot_data(isnan(plot_data)) = nanmean(plot_data);
            plot(1:max_tau, plot_data, '-', 'Color', colors(mod(var-1, size(colors,1))+1, :), ...
'LineWidth', 1.5, 'DisplayName', sprintf('Variable %d', var));
end
if idx <= size(used_var_tau_pairs, 1)
            var = used_var_tau_pairs(idx, 1);
            tau = used_var_tau_pairs(idx, 2);
if ~isnan(MI_values(var, tau))
                plot(tau, MI_values(var, tau), 'k.', 'MarkerSize', 15, ...
'DisplayName', sprintf('First Local Minimum (Var %d, τ=%d)', var, tau));
end
end
        title(sprintf('Embedding %d: Mutual Information vs. Time Delay', idx), ...
'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'normal');
        xlabel('$\tau$', 'Interpreter', 'latex', 'FontName', 'Times New Roman', 'FontSize', 12);
        ylabel('Mutual Information', 'FontName', 'Times New Roman', 'FontSize', 12);
        legend('show', 'Location', 'best', 'FontName', 'Times New Roman', 'FontSize', 10, 'Box', 'off');
        set(gca, 'FontName', 'Times New Roman', 'FontSize', 12);
        hold off;
end
else
    fprintf('Warning: MI_values_all is empty, skipping mutual information plots.\n');
end
%% Plot FNN vs. embedding dimension
if ~isempty(fnn_list)
    figure('Name', 'False Nearest Neighbors vs. Embedding Dimension', ...
'Position', [100, 100, 600, 400], ... % Fixed size: 600x400 pixels
'Color', 'white');
    dims = k_init:(k_init + length(fnn_list) - 1);
    plot(dims, fnn_list, '-', 'Color', [0.4 0.6 0.7], ...
'LineWidth', 1.5, 'DisplayName', 'FNN');
    hold on;
    yline(fnn_threshold, 'r--', sprintf('Threshold (%.4f)', fnn_threshold), ...
'LineWidth', 1.5, 'DisplayName', 'Threshold');
    title('False Nearest Neighbors vs. Embedding Dimension', ...
'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'normal');
    xlabel('Embedding Dimension ($T_m$)', 'Interpreter', 'latex', ...
'FontName', 'Times New Roman', 'FontSize', 12);
    ylabel('False Nearest Neighbors (FNN)', ...
'FontName', 'Times New Roman', 'FontSize', 12);
    legend('show', 'Location', 'best', 'FontName', 'Times New Roman', ...
'FontSize', 10, 'Box', 'off');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 12);
    hold off;
else
    fprintf('Warning: fnn_list is empty, skipping FNN plot.\n');
end
%% Output results
fprintf('\nFinal embedding dimension: %d\n', size(embedding, 2));
fprintf('Variable and delay combinations (columns: variable index, delay):\n');
disp([var_list'; delay_list]');
%% Plot time series and reconstructed attractor
figure('Name', 'Time Series and Reconstructed Attractor', ...
'Position', [100, 100, 1200, 400], ... % Fixed size: 1200x400 pixels
'Color', 'white');
subplot(1, 2, 1);
colors = [0.4 0.6 0.7; 0.7 0.4 0.5; 0.5 0.7 0.4];
n_points = size(data, 1); % 获取数据点数
plot(1:n_points, data(:,1), '-', 'Color', colors(1,:), 'LineWidth', 1.5, 'DisplayName', 'Variable 1');
hold on;
if k > 1
    plot(1:n_points, data(:,2), '-', 'Color', colors(2,:), 'LineWidth', 1.5, 'DisplayName', 'Variable 2');
end
if k > 2
    plot(1:n_points, data(:,3), '-', 'Color', colors(3,:), 'LineWidth', 1.5, 'DisplayName', 'Variable 3');
end
title('Original Time Series', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'normal');
xlabel('Time', 'FontName', 'Times New Roman', 'FontSize', 12);
ylabel('Value', 'FontName', 'Times New Roman', 'FontSize', 12);
legend('show', 'Location', 'best', 'FontName', 'Times New Roman', 'FontSize', 10, 'Box', 'off');
set(gca, 'FontName', 'Times New Roman', 'FontSize', 12);
xlim([1 n_points]); %途中
hold off;
subplot(1, 2, 2);
color = [0.4 0.6 0.7];
if size(embedding, 2) >= 3
    plot3(embedding(:,1), embedding(:,2), embedding(:,3), 'Color', color, 'LineWidth', 1.2);
    title('3D Reconstructed Attractor', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'normal');
    xlabel('Dimension 1', 'FontName', 'Times New Roman', 'FontSize', 12);
    ylabel('Dimension 2', 'FontName', 'Times New Roman', 'FontSize', 12);
    zlabel('Dimension 3', 'FontName', 'Times New Roman', 'FontSize', 12);
    set(gca, 'XTick', [], 'YTick', [], 'ZTick', []);
    set(gca, 'Color', 'white', 'FontName', 'Times New Roman', 'FontSize', 12);
elseif size(embedding, 2) == 2
    plot(embedding(:,1), embedding(:,2), 'Color', color, 'LineWidth', 1.2);
    title('2D Reconstructed Attractor', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'normal');
    xlabel('Dimension 1', 'FontName', 'Times New Roman', 'FontSize', 12);
    ylabel('Dimension 2', 'FontName', 'Times New Roman', 'FontSize', 12);
    set(gca, 'XTick', [], 'YTick', []);
    set(gca, 'Color', 'white', 'FontName', 'Times New Roman', 'FontSize', 12);
else
    plot(embedding(:,1), zeros(size(embedding,1),1), 'Color', color, 'LineWidth', 1.2);
    title('1D Projection', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'normal');
    xlabel('Dimension 1', 'FontName', 'Times New Roman', 'FontSize', 12);
    ylabel('None', 'FontName', 'Times New Roman', 'FontSize', 12);
    set(gca, 'XTick', [], 'YTick', []);
    set(gca, 'Color', 'white', 'FontName', 'Times New Roman', 'FontSize', 12);
end
tight_layout();
%% Construct target vector for univariate prediction
x = data(:,1);
n_rows = size(embedding,1);
%% 一步预测
% Y = x(end - n_rows + 2:end, :);

%% 4步预测
Y = x(end - n_rows + 5:end, :);
fprintf('Final matrix dimensions: multivariate embedding=%dx%d, target vector=%dx1\n', ...
        size(embedding, 1), size(embedding, 2), length(Y));
% Save results
writematrix(embedding, 'embedding_multi.csv');
writematrix(Y, 'target_Y.csv');
fprintf('Multivariate embedding matrix and target vector saved as embedding_multi.csv and target_Y.csv\n');
%% Functions
function fnn_ratio = compute_fnn(T_m, T_m1, R_thresh, A_thresh, original_data)
    n_pts = min(size(T_m, 1), size(T_m1, 1));
    R_a = std(original_data(:));
    dist_m = pdist2(T_m, T_m);
    dist_m(logical(eye(size(dist_m)))) = inf;
    [min_dist, nn_idx] = min(dist_m, [], 2);
    count_fnn = 0;
for i = 1:n_pts
        j = nn_idx(i);
if j > n_pts || j <= 0
continue;
end
        dist1 = norm(T_m(i,:) - T_m(j,:));
        dist2 = norm(T_m1(i,:) - T_m1(j,:));
        condition1 = (dist1 > 0) && (abs(dist2 - dist1)/dist1 > R_thresh);
        condition2 = (dist2/R_a > A_thresh);
if condition1 || condition2
            count_fnn = count_fnn + 1;
end
end
    fnn_ratio = count_fnn / n_pts;
end
function mi = compute_mi(x, y)
    n = min(length(x), length(y));
    x = x(1:n);
    y = y(1:n);
    iqr_x = iqr(x); iqr_y = iqr(y);
    nbins_x = ceil((max(x) - min(x)) / (2 * iqr_x * n^(-1/3)));
    nbins_y = ceil((max(y) - min(y)) / (2 * iqr_y * n^(-1/3)));
    nbins = min(nbins_x, nbins_y);
    nbins = max(10, min(nbins, 50));
    hist2d = histcounts2(x, y, nbins);
    hist2d = hist2d / sum(hist2d(:));
    px = sum(hist2d, 2);
    py = sum(hist2d, 1);
    mi = 0;
for i = 1:nbins
for j = 1:nbins
if hist2d(i,j) > 0 && px(i) > 0 && py(j) > 0
                mi = mi + hist2d(i,j) * log2(hist2d(i,j) / (px(i) * py(j)));
end
end
end
end
function [opt_value, opt_tau] = find_first_local_minimum(values, varargin)
    p = inputParser;
    addParameter(p, 'Tolerance', 1e-10, @isnumeric);
    addParameter(p, 'Threshold', exp(-1), @isnumeric);
    addParameter(p, 'MinPeakProminence', 0, @isnumeric);
    parse(p, varargin{:});
    tol = p.Results.Tolerance;
    threshold = p.Results.Threshold;
    n = length(values);
if n >= 3
for i = 2:(n-1)
if ~isnan(values(i)) && ~isnan(values(i-1)) && ~isnan(values(i+1))
if values(i) < values(i-1) && values(i) < values(i+1)
                    opt_value = values(i);
                    opt_tau = i;
return;
end
end
end
end
    valid_values = values(~isnan(values));
if isempty(valid_values)
        opt_value = inf;
        opt_tau = 1;
return;
end
    reference_value = nanmean(values);
    target_value = reference_value * threshold;
    below_threshold = find(values < target_value & ~isnan(values), 1);
if ~isempty(below_threshold)
        search_window = max(1, below_threshold-5):min(n, below_threshold+5);
        valid_values = values(search_window);
        valid_values(isnan(valid_values)) = inf;
        [~, stable_idx] = min(abs(valid_values - target_value));
        opt_tau = search_window(stable_idx);
        opt_value = values(opt_tau);
return;
end
    [opt_value, opt_tau] = min(valid_values);
    opt_tau = find(values == opt_value & ~isnan(values), 1);
end
function tight_layout()
    set(gcf, 'Renderer', 'painters');
    subplots = findobj(gcf, 'Type', 'axes');
for i = 1:length(subplots)
        set(subplots(i), 'Position', get(subplots(i), 'Position') .* [1 1 0.9 0.9] + [0.05 0.05 0 0]);
end
end