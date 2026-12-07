%[valIND,trainIND] = VALTRAINDIV(TrValIND,nVal)
% VALTRAINDIV is a function for the (random) selection of the training and
% validation indices of a dataset used for training an Artificial Neural
% Network (ANN). In particular VALTRAINDIV is used by the script
% NN_small_dataset.m, an ANN tool for small dataset.
%
% VALTRAINDIV takes as inputs:
% - TrValIND: list of the indices of elements to be used for training and
%             validation;
% - nVal: number of elements (to be random choose on TrValIND) of
%         validation set.
%
% VALTRAINDIV gives as outputs:
% - trainIND: list of the indices of training set;
% - valIND: list of the indices of validation set.

function [trainIND, valIND] = ValTrainDiv(TrValIND,nVal)

indi = randperm(length(TrValIND));
trainIND = sort(TrValIND(indi(1, nVal+1:length(TrValIND))));
valIND = sort(TrValIND(indi(1, 1:nVal)));

end