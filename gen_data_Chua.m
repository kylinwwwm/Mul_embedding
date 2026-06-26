% 参数设置
dt = 0.01;
t = 0:dt:100;
init = [0.1, 0.0, 0.0];

% 求解Chua电路微分方程
[~, chua] = ode45(@chua_system, t, init);

% 提取x, y, z轨迹
x = chua(:,1);
y = chua(:,2);
z = chua(:,3);

%% 绘制三维相图
figure;
plot3(x, y, z, 'Color', [99/255, 184/255, 255/255], 'LineWidth', 1);
title('Chua电路三维相图');
xlabel('x');
ylabel('y');
zlabel('z');
view(20, 30);
axis tight;

% 取消网格和阴影背景
grid off;
set(gca, 'Color', 'white');  % 设置坐标轴区域为白色

% 去除所有轴刻度，但保留坐标轴线
set(gca, 'XTick', [], 'YTick', [], 'ZTick', []);


%% 归一化（Min-Max）
normalized_x = (x - min(x)) / (max(x) - min(x));
normalized_y = (y - min(y)) / (max(y) - min(y));
normalized_z = (z - min(z)) / (max(z) - min(z));

%% 保存XZ投影数据到CSV文件
data = [normalized_x normalized_y];
filename = 'chua_data.csv';
writematrix(data, filename);
fprintf('归一化数据已保存到 %s\n', filename);

%% 单变量时间延迟嵌入
% 嵌入维度和延迟
E = 3;
tau = 15;

% 构造延迟嵌入矩阵
N = length(z) - (E - 1) * tau;
embedding = zeros(N, E);
for i = 1:E
    embedding(:, i) = z((1:N) + (i - 1) * tau);
end

%% 可视化嵌入结果
figure;
plot3(embedding(:,1), embedding(:,2), embedding(:,3), ...
    'Color', [99/255, 184/255, 255/255], 'LineWidth', 1.2);
title('单变量延迟嵌入重建吸引子');

xlabel('z(t)');
ylabel('z(t+\tau)');
zlabel('z(t+2\tau)');

view(20, 30);
axis tight;

% 可视化要求
grid off;                          % 无网格
set(gca, 'Color', 'white');        % 背景白色
set(gca, 'XTick', [], 'YTick', [], 'ZTick', []);  % 无刻度


%% Chua 电路微分方程
function dydt = chua_system(t, y)
    % 参数设置
    alpha = 15.6;
    beta = 28;
    m0 = -1.143;
    m1 = -0.714;

    % 非线性函数
    h = m1 * y(1) + 0.5 * (m0 - m1) * (abs(y(1) + 1) - abs(y(1) - 1));

    % 方程定义
    dydt = zeros(3,1);
    dydt(1) = alpha * (y(2) - y(1) - h);
    dydt(2) = y(1) - y(2) + y(3);
    dydt(3) = -beta * y(2);
end
