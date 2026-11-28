#pragma once

#include "SupervisedLib/DecisionTree.h"
#include "SupervisedLib/LinearRegression/LinearRegression.h"
#include "SupervisedLib/LinearRegression/RidgeRegression.h"
#include "SupervisedLib/LinearRegression/LassoRegression.h"
#include "SupervisedLib/KNearestNeighbors.h"

template<class TModel, class TMatrix, class TVector>
class TFittingMultiRegressionTestSimple
{
public:
    TFittingMultiRegressionTestSimple(){}
    ~TFittingMultiRegressionTestSimple(){}

    void Test(const std::string& fileCVSPath);

};


void FittingMultiRegressionTestSimple();

typedef TFittingMultiRegressionTestSimple< ML::supervised::CLinearRegression,  ML::numerics::CMatrix ,  ML::numerics::CVector> TFittingMultiRegressionRegression;
typedef TFittingMultiRegressionTestSimple< ML::supervised::CKNNRegressor,  ML::numerics::CMatrix ,  ML::numerics::CVector> TFittingMultiRegressionKNNRegressor;
typedef TFittingMultiRegressionTestSimple< ML::supervised::CDecisionTreeRegressor,  ML::numerics::CMatrix ,  ML::numerics::CVector> TFittingMultiRegressionTreeRegressor;
typedef TFittingMultiRegressionTestSimple< ML::supervised::CRidgeRegression,  ML::numerics::CMatrix ,  ML::numerics::CVector> TFittingMultiRegressionRidgeRegression;
typedef TFittingMultiRegressionTestSimple< ML::supervised::CLassoRegression,  ML::numerics::CMatrix ,  ML::numerics::CVector> TFittingMultiRegressionLassoRegression;