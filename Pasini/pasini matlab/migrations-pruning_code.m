% This script is for the reconstruction of migration rate from sahelian countries
% towards Italy (for more details see Pasini, Amendola, Linear and nonlinear influences
% of climatic changes on migration flows: A case study for the Mediterranean
% bridge, Env. Res. Com., 2019). 
% 
% In this configuration it works using as predictors data of shaelian countries,
% contained in 'migrations_datset.xlsx' as:
% - mean annual precipitation; 
% - mean annual temperature;
% - number of hours with temperature above 30 degrees during the growing season;
% - amount of cereal yields; 
% The idea is to predict the ln of the migration rate from the single country 
% of the sahelian belt towards Italy. 
% Taking into account subsets of these four predictors it is possible to apply
% the so called "pruning" strategy, to establish the importance of each single 
% predictor in the reconstruction of the migration rate (see again the previous 
% reference for more details).

clear
close all
clc

% Data selection
[NUMdata, TXTdata, RAWdata] = xlsread('migrations_dataset.xlsx'); % All dataset
H_Tover30 = xlsread('migrations_dataset.xlsx','AIK1:AIK342'); % predictor selection: Number of hours with T>30 C during growing season
Yield = xlsread('migrations_dataset.xlsx','QX1:QX342'); % predictor selection: Cereal yield
vettColonneIN = [14, 15]; % Other predictors selection, by their position in the data file (14 prec, 15 temperature)
Ninput = length(vettColonneIN);   %numero di variabili in input 
vettColTG = 17; % Target position
Ntarget = length(vettColTG); % Number of target
      
% Neural Network parameters specification
EnsNum = 20;  % Number of ensemble members
neurons = [4]; % Number of neurons of hidden layer
max_ep = 5000; % Maximum number of training epochs
min_mse = 0.; % Minimum mse for training
goodperf = 0.160; % Minimum accepted performance
learningRate = 0.35;                    
momento = 0.6;                

%% Matrices Definition
inputMatrTEMP = [NUMdata(:,vettColonneIN)'; H_Tover30'; Yield'];
targetMatrTEMP = NUMdata(:,vettColTG)';

% Some data is nan, so I do not consider them:
allData = [inputMatrTEMP; targetMatrTEMP];
res = allData(:,~any(isnan(allData),1));

%NOTE: sometimes it could be useful to use ranomically mixed data, in order to
%avoid to consider some correlation between them, here for semplicity we do
% not consider randomically mixed data
targetMatr = res(end,:); % Target data
inputMatr = res(1:end-1,:); % Predictors data
Npattern = length(targetMatr); % Length of my dataset


% Number of elements of validation set (generally, in literature, it is reccomended to use about 10% of the whole dataset)
nval = round(Npattern/10); 
matrensembleNN = zeros(Ntarget,Npattern,EnsNum); % Array for Neural Network results
matrensembleLin = zeros(Ntarget,Npattern,EnsNum); % Array for Linear Regression results

y = zeros(size(targetMatr));
ynorm = zeros(size(targetMatr)); 
ylin = zeros (size(targetMatr));
ylinNorm = zeros (size(targetMatr));

%% Matrices normalization
[targetMatrNorm,targetMatrS] = mapminmax(targetMatr);
inputMatrNorm = mapminmax(inputMatr);

%% Neural Network definition
net = newff(inputMatrNorm,targetMatrNorm,neurons,{'tansig' 'purelin'},'traingdm'); 

%% Figure 1 - Reconstruction of the dataset by neural network model
scrsz = get(0,'ScreenSize');
fig1 = figure('Position',[1 scrsz(2) scrsz(3) scrsz(4)]);
plot(targetMatr,'k+','LineWidth',1); %Target
hold on
grid on
ylabel('arbitrary units [au]')
xlabel('time [years]')

%% Figure 2 - Reconstruction of the dataset by linear regression model
scrsz = get(0,'ScreenSize');
fig2 = figure('Position',[1 scrsz(2) scrsz(3) scrsz(4)]);
plot(targetMatr,'k+','LineWidth',1); %Target
hold on
grid on
ylabel('arbitrary units [au]')
xlabel('time [years]')

%% NEURAL NETWORK TRAINING-VALIDATION-TEST
for numensemble = 1:EnsNum 
    
    for i=1:Npattern         
        if(i==1)
            TrValIND = (2:Npattern);
        elseif(i==Npattern)
            TrValIND = (1:Npattern-1);
        else
            TrValIND = [(1:i-1) (i+1:Npattern)];
        end
        
        [trainIND, valIND] = ValTrainDiv(TrValIND,nval); %Random choice of training and validation
        net.divideFcn = 'divideind';
        net.divideParam.trainInd = trainIND;
        net.divideParam.valInd = valIND;
        net.divideParam.testInd = i;
        
        net.performFcn = 'mse'; 
        net.trainParam.lr = learningRate; 
        net.trainParam.showWindow=0;
        net.trainParam.show = 25;
        net.trainParam.max_fail = 20;
        net.trainParam.mc = momento;
        net.trainParam.epochs = max_ep;
        net.trainParam.goal = min_mse;
        net.trainParam.min_grad = 0; 
                
        for k = 1:100
           net = init(net);
           [net,tr] = train(net,inputMatrNorm,targetMatrNorm);
           disp('Membro di ensemble numero: ')
           disp(num2str(numensemble))
           disp('Campione di test numero: ')
           disp(i)
           disp('Ciclo interno numero: ')
           disp(k)
           disp('Motivo di stop: ')
           disp(tr.stop)
           disp('Epoca di stop:')
           disp(tr.best_epoch)  
   
           if(tr.best_epoch < 100) % If the number of epochs of convergence is lesser than 100, training is performed again
               continue;
           end
           
           % Linear regression
           inputMatrLin = [ones(1,Npattern); inputMatrNorm];         
           Pfit = regress((targetMatrNorm(:,trainIND))', (inputMatrLin(:,trainIND))');
           
           if(tr.perf(1,tr.best_epoch+1)<=goodperf) % If performance is lesser than minimum accepted performance
 
               % Neural Network simpulation
               ynorm(:,i) = sim(net,inputMatrNorm(:,i)); 
               y(:,i) = mapminmax('reverse',ynorm(:,i),targetMatrS);
                             
               % Linear regression simulation
               ylinNorm(:,i) = (inputMatrLin(:,i))'*Pfit; 
               ylin(:,i) = mapminmax('reverse',ylinNorm(:,i),targetMatrS);
                              
               break;                                 
           else 
           end                                        
   
        end
    end
    % Plot and storage of simulations
    figure(1)
    plot(y,'r');
    matrensembleNN(:,:,numensemble) = y;
    figure(2)
    plot(ylin,'r');
    matrensembleLin(:,:,numensemble) = ylin;
        
end

ENS_MEAN = mean(matrensembleNN,3);
ENS_MEAN_lin = mean(matrensembleLin,3);
matrensembleNN(1,:,21) = ENS_MEAN;
matrensembleLin(1,:,21) = ENS_MEAN_lin;

% Save data
% Neural net
xlswrite('Neural_network_simulations.xlsx', targetMatr', 1, ['A2:A',num2str(Npattern)])
xlswrite('Neural_network_simulations.xlsx', squeeze(matrensembleNN), 1, ['B2:V',num2str(Npattern)])
% Linear reg
xlswrite('Linear_regression_simulations.xlsx', targetMatr', 1, ['A2:A',num2str(Npattern)])
xlswrite('Linear_regression_simulations.xlsx', squeeze(matrensembleLin), 1, ['B2:V',num2str(Npattern)])

% Save images
% Neural net
figure(1)
plot(ENS_MEAN,'b','LineWidth',3)
tit_NN =('Neural network reconstruction');
title(tit_NN,'fontsize',12)
saveas(fig1, 'Pred_Prec_Temp_OreT30_Yield_NeuNet.fig','fig');
% Linear reg
figure(2)
plot(ENS_MEAN_lin,'b','LineWidth',3)
tit_lin =('Linear regression reconstruction');
title(tit_lin,'fontsize',12)
saveas(fig2, 'Pred_Prec_Temp_OreT30_Yield_LinReg.fig','fig');
