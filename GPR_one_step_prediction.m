clc; clear;close all;

numRuns = 1;
results = zeros(numRuns, 2); 


for run = 1:numRuns
    %% Load embedding matrices
    multi_embedding = csvread('embedding_multi.csv');
    single_embedding = csvread('target_Y.csv');
    
    %% Set parameters
    sigmaK = 8; % Kernel scale
    alpha = 1; % Regularization parameter
    
    %% Prepare predictor and target variables
    Xy = multi_embedding;
    Y = single_embedding;
    
    %% Split training and test sets
    N = length(Y);
    ratio = 0.5;
    Ntrain = floor(N * ratio);

    idxTrn = 1:Ntrain;         
    idxTest = (Ntrain+1):N;     
    Xtrain = Xy(idxTrn, :);
    Ytrain = Y(idxTrn);
    Xtest = Xy(idxTest, :);
    Ytest = Y(idxTest);
    
    %% Standardize training data
    [Ztrain, tr_mu, tr_sigma] = zscore(Xtrain);
    tr_sigma(tr_sigma == 0) = 1;
    
    %% Standardize test data using training mean and sigma
    Ztest = (Xtest - tr_mu) ./ tr_sigma;
    
    %% Train Gaussian Process Regression model
    Mdl = fitrkernel(Ztrain, Ytrain, 'KernelScale', sigmaK, 'Lambda', alpha/N);
    
    %% Predict on test data
    YFit = predict(Mdl, Ztest);
    
    %% Compute loss (RMSE) on test data
    L = loss(Mdl, Ztest, Ytest, 'LossFun', 'mse');
    LL = sqrt(L) / std(Ytest);
    
    %% Compute correlation coefficient on test data
    YY = [YFit Ytest];
    CO = corr(YY);
    
    %% 存储结果
    results(run, 1) = LL; % 存储RMSE
    results(run, 2) = CO(1,2); % 存储相关系数
    
    %% 输出本次运行结果
    fprintf('Run %d:\n', run);
    fprintf('Normalized RMSE (Test): %.4f\n', LL);
    fprintf('Correlation coefficient (Test): %.4f\n', CO(1,2));
    
    %% Plot prediction results for test data (Line Plot)
    figure('Name', sprintf('Run %d: Observed and Predicted Test Values', run), ...
        'Position', [100, 100, 820, 400], ...
        'Color', 'white');
    hold on;
    colors = [0.45 0.70 0.90; 0.93 0.60 0.70];
    plot(1:length(Ytest), Ytest, '-', 'Color', colors(1,:), 'LineWidth', 1.8, 'DisplayName', 'Observed Values');
    plot(1:length(Ytest), YFit, '--', 'Color', colors(2,:), 'LineWidth', 1.8, 'DisplayName', 'Predicted Values');
    STD = std(Ytest);
    xy = (1:length(Ytest))';
    y1 = Ytest - STD;
    y2 = Ytest + STD;
    patch([xy; flipud(xy)], [y1; flipud(y2)], 'k', 'FaceAlpha', 0.15, 'EdgeColor', 'none', 'DisplayName', '±1 STD');
    title(sprintf('Prediction Results  (RMSE: %.4f, \\rho: %.4f)',  LL, CO(1,2)), ...
        'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'normal');
    xlabel('k', 'FontName', 'Times New Roman', 'FontSize', 12);
    ylabel('Target Values', 'FontName', 'Times New Roman', 'FontSize', 12);
    legend('show', 'Location', 'best', 'FontName', 'Times New Roman', 'FontSize', 10, 'Box', 'off');
    x_max = length(Ytest);
    x_ticks = linspace(1, x_max, 6);
    x_tick_labels = round(linspace(0, x_max, 6));
    x_margin = x_max * 0.05;
    xlim([1 - x_margin, x_max + x_margin]);
    ax = gca;
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 12, ...
        'Box', 'on', ...
        'LineWidth', 1.0, ...
        'XTick', x_ticks, ...
        'XTickLabel', x_tick_labels, ...
        'XMinorTick', 'off', 'YMinorTick', 'off', ...
        'TickDir', 'out', ...
        'XAxisLocation', 'bottom', ...
        'YAxisLocation', 'left', ...
        'XColor', 'k', 'YColor', 'k');
    box off
    ax1 = axes('Position', get(gca, 'Position'), 'XAxisLocation', 'top', ...
        'YAxisLocation', 'right', 'Color', 'none', 'XColor', 'k', 'YColor', 'k');
    set(ax1, 'LineWidth', 1.0, 'XTick', [], 'YTick', []);
    hold off
    grid off;
    print('-dpng', '-r300', sprintf('prediction_results_test_run%d.png', run));
    hold off;
end
