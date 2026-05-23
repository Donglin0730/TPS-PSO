%% ==================== TPSPSO 核心算法主体 ====================
% 粒子群初始化
positions = zeros(numParticles, dim);
densityBasedInitRatio = 0.8;
for i = 1:numParticles
    if rand < densityBasedInitRatio
        [~, denseIndices] = sort(pestDensityWeights, 'descend');
        densePestX = pestX(denseIndices(1:round(numPests*0.4)));
        densePestY = pestY(denseIndices(1:round(numPests*0.4)));
        
        selectedIndices = [];
        while length(selectedIndices) < numLamps
            if rand < 0.8
                randPestIdx = randi(length(densePestX));
                targetX = densePestX(randPestIdx);
                targetY = densePestY(randPestIdx);
            else
                targetX = rand() * x;
                targetY = rand() * y;
            end
            
            distances = sqrt((lampX - targetX).^2 + (lampY - targetY).^2);
            [~, sortedIdx] = sort(distances);
            for idx = 1:length(sortedIdx)
                candidateIdx = sortedIdx(idx);
                if ~ismember(candidateIdx, selectedIndices)
                    selectedIndices = [selectedIndices, candidateIdx];
                    break;
                end
            end
        end
        positions(i, selectedIndices) = 1;
    else
        indices = randperm(dim, numLamps);
        positions(i, indices) = 1;
    end
end

% 聚类初始化
[clusterIdx, ~] = kmeans(positions, numClusters);

% 速度初始化
velMax = 2;
velocities = rand(numParticles, dim) * velMax - velMax/2;

% 最优解初始化
pbestPositions = positions;
pbestScores = zeros(numParticles, 1);
gbestPosition = zeros(1, dim);
gbestScore = -Inf;
historicalBestScore = gbestScore;
historicalBestPosition = gbestPosition;

% 初始适应度计算
for i = 1:numParticles
    [score, actualCoverage] = calculateCoverage( ...
        positions(i, :), lampX, lampY, pestX, pestY, lampRange, ...
        pestDensityWeights, highDensityPestIndices, densityBasedPenalty);
    
    lampCountDiff = abs(sum(positions(i, :)) - numLamps);
    constraintPenalty = (numPests/5) * lampCountDiff;
    if lampCountDiff > 0
        score = score - constraintPenalty;
    end
    
    pbestScores(i) = score;
    if score > gbestScore
        gbestScore = score;
        gbestPosition = positions(i, :);
        historicalBestScore = score;
        historicalBestPosition = positions(i, :);
    end
end

%% 三阶段PSO主循环
optStart = tic;
iter = 0;
while toc(optStart) < maxRunTime && iter < maxIterations
    iter = iter + 1;
    
    % 动态更新多样性阈值
    diversityThreshold = baseDiversityThreshold * (1 - 0.5 * (iter / maxIterations));
    
    % ====================== 阶段1：全局探索 ======================
    if iter <= stage1Iter
        w_start = 0.9; w_end = 0.7;
        w = w_start - (w_start - w_end) * (iter/stage1Iter);
        c1 = 2.5; c2 = 0.5;
        mutationRate = 0.1 * (1 - iter/stage1Iter);
        
    % ====================== 阶段2：动态自适应搜索 ======================
    elseif iter <= stage1Iter + stage2Iter
        % 聚类更新
        if mod(iter, clusterUpdateInterval) == 0 || iter == stage1Iter + 1
            [clusterIdx, ~] = kmeans(positions, numClusters);
        end
        
        % 参数自适应
        w = 0.7 - 0.3 * ((iter-stage1Iter)/stage2Iter);
        c1 = 2.0 - 1.0 * ((iter-stage1Iter)/stage2Iter);
        c2 = 1.0 + 1.0 * ((iter-stage1Iter)/stage2Iter);
        
        % 多样性驱动变异率
        diversity = calculateDiversity(positions, dim);
        currentDiversityRatio = diversity / diversityThreshold;
        mutationRate = 0.1 * max(1, 2 - currentDiversityRatio);
        mutationRate = min(mutationRate, 0.5);
        
        % 差异化搜索
        if ~isempty(clusterIdx)
            for i = 1:numParticles
                if clusterIdx(i) == 1
                    positions(i, :) = applyLocalSearch(positions(i, :), 1, 4, lampX, lampY, pestX, pestY, lampRange, numLamps, dim);
                else
                    positions(i, :) = globalPerturbation(positions(i, :), dim, numLamps);
                end
            end
        end
        
    % ====================== 阶段3：Q-learning局部开发 + SRS精细搜索 ======================
    else
        w = 0.4;
        c1 = 0.5; c2 = 2.5;
        
        % 探索率递减
        epsilon = 1/sqrt(numOperators) - (1/sqrt(numOperators) * 0.5) * ((iter-stage1Iter-stage2Iter)/stage3Iter);
        
        % 精英提取
        eliteCount = max(1, floor(numParticles*eliteRate));
        [~, eliteIdx] = sort(pbestScores, 'descend');
        eliteSet = positions(eliteIdx(1:eliteCount), :);
        
        % Q-learning自适应算子选择
        for i = 1:size(eliteSet, 1)
            if rand < epsilon
                opIdx = randi(numOperators);
            else
                [~, opIdx] = max(Q_table);
            end
            
            % 算子应用
            oldScore = calculateCoverage(eliteSet(i, :), lampX, lampY, pestX, pestY, lampRange, ...
                pestDensityWeights, highDensityPestIndices, densityBasedPenalty);
            newPosition = applyLocalSearch(eliteSet(i, :), opIdx, opIdx, lampX, lampY, pestX, pestY, lampRange, numLamps, dim);
            newScore = calculateCoverage(newPosition, lampX, lampY, pestX, pestY, lampRange, ...
                pestDensityWeights, highDensityPestIndices, densityBasedPenalty);
            
            % Q表更新
            reward = newScore - oldScore;
            Q_table(opIdx) = Q_table(opIdx) + q_alpha * (reward + gamma * max(Q_table) - Q_table(opIdx));
            usageMatrix(opIdx) = usageMatrix(opIdx) + 1;
            impactMatrix(opIdx) = impactMatrix(opIdx) + reward;
            
            % 概率更新
            probMatrix = (usageMatrix / sum(usageMatrix + eps)) .* (impactMatrix / max(impactMatrix+eps));
            probMatrix = probMatrix / sum(probMatrix + eps);
            
            % SRS后处理精细搜索
            [optimizedPosition, optimizedScore] = ...
                adaptivePostProcessOptimization(newPosition, newScore, lampX, lampY, pestX, pestY, ...
                lampRange, pestDensityWeights, highDensityPestIndices, densityBasedPenalty, ...
                numLamps, dim, totalHighDensityPests, numPests, ...
                postProcessMaxSearch, postProcessBaseSearch, postProcessIncrement, ...
                maxPestAttempts, maxLampAttempts);
            
            if optimizedScore > newScore
                newPosition = optimizedPosition;
            end
            eliteSet(i, :) = newPosition;
        end
        
        % 精英替换
        positions(eliteIdx(1:eliteCount), :) = eliteSet;
        
        % 阶段3变异率
        mutationRate = 0.05 - 0.04 * ((iter - stage1Iter - stage2Iter) / stage3Iter);
        mutationRate = max(0.01, min(0.05, mutationRate));
    end
    
    % ====================== 粒子适应度评估与最优值更新 ======================
    for i = 1:numParticles
        [score] = calculateCoverage( ...
            positions(i, :), lampX, lampY, pestX, pestY, lampRange, ...
            pestDensityWeights, highDensityPestIndices, densityBasedPenalty);
        
        lampCountDiff = abs(sum(positions(i, :)) - numLamps);
        constraintPenalty = (numPests/5) * lampCountDiff;
        if lampCountDiff > 0
            score = score - constraintPenalty;
        end
        
        % 更新个体最优
        if score > pbestScores(i)
            pbestScores(i) = score;
            pbestPositions(i, :) = positions(i, :);
        end
        
        % 更新全局最优
        if score > gbestScore
            gbestScore = score;
            gbestPosition = positions(i, :);
            if score > historicalBestScore
                historicalBestScore = score;
                historicalBestPosition = positions(i, :);
            end
        end
    end
    
    % ====================== 变异操作 ======================
    for i = 1:numParticles
        if ~isequal(positions(i, :), historicalBestPosition) && rand < mutationRate
            lampIndices = find(positions(i, :) == 1);
            nonLampIndices = find(positions(i, :) == 0);
            
            if ~isempty(lampIndices) && ~isempty(nonLampIndices)
                mutateCount = max(1, min(floor(numLamps/10), floor(2 * (1 - diversity/ diversityThreshold) + 1)));
                mutateCount = min(mutateCount, numel(lampIndices));
                
                mutateLamps = lampIndices(randperm(numel(lampIndices), mutateCount));
                newLamps = nonLampIndices(randperm(numel(nonLampIndices), mutateCount));
                
                positions(i, mutateLamps) = 0;
                positions(i, newLamps) = 1;
                
                % 数量约束修正
                lampCount = sum(positions(i, :));
                if lampCount < numLamps
                    missing = numLamps - lampCount;
                    addIndices = find(positions(i, :) == 0);
                    positions(i, addIndices(randperm(numel(addIndices), missing))) = 1;
                elseif lampCount > numLamps
                    excess = lampCount - numLamps;
                    removeIndices = find(positions(i, :) == 1);
                    positions(i, removeIndices(randperm(numel(removeIndices), excess))) = 0;
                end
            end
        end
    end
    
    % ====================== 早熟收敛预防（种群重置） ======================
    diversity = calculateDiversity(positions, dim);
    if diversity < diversityThreshold
        resetRate = minResetRate + (maxResetRate - minResetRate) * (1 - diversity/diversityThreshold);
        numToReset = floor(numParticles * resetRate);
        resetIndices = randperm(numParticles, numToReset);
        
        % 保护精英与历史最优
        eliteCount = max(1, floor(numParticles * eliteRate));
        [~, eliteIndices] = sort(pbestScores, 'descend');
        eliteIndices = eliteIndices(1:eliteCount);
        resetIndices = setdiff(resetIndices, eliteIndices);
        
        % 粒子重置
        for i = 1:length(resetIndices)
            idx = resetIndices(i);
            basePosition = historicalBestPosition;
            keepRate = 0.3 + 0.4 * (diversity/diversityThreshold);
            numKeep = max(1, floor(numLamps * keepRate));
            
            keptIndices = find(basePosition == 1);
            keptIndices = keptIndices(randperm(numel(keptIndices), min(numKeep, numel(keptIndices))));
            
            newSolution = zeros(1, dim);
            newSolution(keptIndices) = 1;
            remainingIndices = setdiff(1:dim, keptIndices);
            numToAdd = numLamps - sum(newSolution);
            
            if numToAdd > 0
                positions(idx, :) = newSolution;
                velocities(idx, :) = rand(1, dim) * velMax - velMax/2;
            end
        end
    end
    
    % ====================== PSO速度与位置更新 ======================
    for i = 1:numParticles
        velocities(i, :) = w * velocities(i, :) + ...
            c1 * rand(1, dim) .* (pbestPositions(i, :) - positions(i, :)) + ...
            c2 * rand(1, dim) .* (gbestPosition - positions(i, :));
        
        velocities(i, :) = max(min(velocities(i, :), velMax), -velMax);
        probabilities = 1 ./ (1 + exp(-velocities(i, :)));
        newPos = rand(1, dim) < probabilities;
        
        % 固定灯数量约束
        lampCount = sum(newPos);
        if lampCount > numLamps
            excess = lampCount - numLamps;
            idx = find(newPos == 1);
            newPos(idx(randperm(length(idx), excess))) = 0;
        elseif lampCount < numLamps
            missing = numLamps - lampCount;
            idx = find(newPos == 0);
            newPos(idx(randperm(length(idx), missing))) = 1;
        end
        
        positions(i, :) = newPos;
    end
    
    % ====================== 历史最优保护 ======================
    historicalBestInPopulation = false;
    for i = 1:numParticles
        if isequal(positions(i, :), historicalBestPosition)
            historicalBestInPopulation = true;
            break;
        end
    end
    
    if ~historicalBestInPopulation
        [~, worstIdx] = min(pbestScores);
        positions(worstIdx, :) = historicalBestPosition;
        pbestScores(worstIdx) = historicalBestScore;
        pbestPositions(worstIdx, :) = historicalBestPosition;
    end
end

%% ====================== 最终后处理优化 ======================
[optimizedPosition, optimizedScore] = ...
    postProcessOptimization(historicalBestPosition, historicalBestScore, lampX, lampY, pestX, pestY, ...
    lampRange, pestDensityWeights, highDensityPestIndices, densityBasedPenalty, ...
    numLamps, dim, totalHighDensityPests);

if optimizedScore > historicalBestScore
    historicalBestPosition = optimizedPosition;
    historicalBestScore = optimizedScore;
end