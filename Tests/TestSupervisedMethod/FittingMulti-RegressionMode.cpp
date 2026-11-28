#include "stdafx.h"
#include "FittingMulti-RegressionMode.h"
#include "DataPipelineLib/CSVFile.h"
#include "DataPipelineLib/CSVPrinter.h"
#include "exception/exc_base.h"
#include "log/logger.h"

#include "DataPipelineLib/Splitting/Splitting.h"
#include "EvaluationLib/Metrics/RegressionMetrics.h"


template class TFittingMultiRegressionTestSimple<ML::supervised::CLinearRegression, ML::numerics::CMatrix, ML::numerics::CVector>;
template class TFittingMultiRegressionTestSimple<ML::supervised::CKNNRegressor, ML::numerics::CMatrix, ML::numerics::CVector>;
template class TFittingMultiRegressionTestSimple<ML::supervised::CDecisionTreeRegressor, ML::numerics::CMatrix, ML::numerics::CVector>;
template class TFittingMultiRegressionTestSimple<ML::supervised::CRidgeRegression, ML::numerics::CMatrix, ML::numerics::CVector>;
template class TFittingMultiRegressionTestSimple<ML::supervised::CLassoRegression, ML::numerics::CMatrix, ML::numerics::CVector>;


struct TResult {

    TResult(double mae, double mse, double rmse, double r2) {
        _MAE = mae;
        _MSE = mse;
        _RMSE = rmse;
        _R2 = r2;
    }

    double _MAE;
    double _MSE;
    double _RMSE;
    double _R2;

};


template<class TModel, class TMatrix, class TVector>
void TFittingMultiRegressionTestSimple<TModel, TMatrix, TVector>::Test(const std::string& fileCVSPath) {
    try {
        ML::data::ICSVFilePtr ptrFile =  ML::data::CCSVFile::Open(fileCVSPath);
        std::vector<std::string> colums = ptrFile->GetColumns();
        std::vector<std::vector<std::string>> columnsVector;
        size_t nCols = colums.size() - 1;

        TVector Y;
        ptrFile->CreateVector("Sales", Y);


        for (unsigned mask = 1; mask < (1u << nCols); ++mask) {
            // 1 .. 2^n - 1
            std::vector<std::string> subset;
            for (int j = 0; j < nCols; ++j) {
                if (mask & (1u << j))
                    subset.push_back(colums[j]);
            }
            columnsVector.push_back(std::move(subset));
        }

        std::vector<TResult> vecResults;

        std::sort(columnsVector.begin(), columnsVector.end(),
            [](const std::vector<std::string>& a, const std::vector<std::string>& b)
            { return a.size() < b.size(); });

        for (size_t i = 0; i < columnsVector.size(); ++i) {
            TMatrix X;
            ptrFile->CreateMatrix(columnsVector[i], X);
            ML::data::SSplitOptions options;
            options.shuffle = false;
            ML::data::TSplit<double, double> splitData =  ML::data::CSplitting::Split(X,Y, options);
            TModel model;
            model.Fit(splitData.train.x, splitData.train.y);


            ML::numerics::CVector y_pred = model.Predict(splitData.test.x);

            double MAE =  ML::evaluation::CRegressionMetrics::MAE(splitData.test.y,y_pred);
            double MSE =  ML::evaluation::CRegressionMetrics::MSE(splitData.test.y,y_pred);
            double RMSE =  ML::evaluation::CRegressionMetrics::RMSE(splitData.test.y,y_pred);
            double R2 =  ML::evaluation::CRegressionMetrics::R2(splitData.test.y,y_pred);

            vecResults.push_back({MAE,MSE,RMSE,R2});

        }

        for (size_t i = 0; i < columnsVector.size(); ++i)
        {
            const std::vector<std::string>& cols = columnsVector[i];
            std::string message;
            for (size_t j = 0; j < cols.size(); ++j) {

                std::string col = cols[j];
                if (col.empty())
                    col = "No name";

                if (j != 0)
                    message +=", ";
                message +=  col;
            }

           const TResult& result = vecResults[i];
           message +=": ";
           message += CommonLib::str_format::AStrFormatSafeT("MAE: {0}, MSE: {1}, RMSE: {2}, R2: {3}",result._MAE,result._MSE,result._RMSE,result._R2);
           Log.Info(message);
        }
    }

    catch (std::exception& e) {
        CommonLib::CExcBase::RegenExc("TRegressionTestSimple", e);
    }
}


void FittingMultiRegressionTestSimple() {


    {
        Log.Info("Linear Regression Test:");
        TFittingMultiRegressionRegression regressionTest;
        regressionTest.Test(TEST_DATA_DIR"/AdvertisingForTestFitting.csv");
    }
    {
        Log.Info("KNN Regression Test:");
        TFittingMultiRegressionKNNRegressor regressionTest;
        regressionTest.Test(TEST_DATA_DIR"/AdvertisingForTestFitting.csv");
    }
    {
        Log.Info("Tree Regression Test:");
        TFittingMultiRegressionTreeRegressor regressionTest;
        regressionTest.Test(TEST_DATA_DIR"/AdvertisingForTestFitting.csv");
    }
    {
        Log.Info("Ridge Regression Test:");
        TFittingMultiRegressionRidgeRegression regressionTest;
        regressionTest.Test(TEST_DATA_DIR"/AdvertisingForTestFitting.csv");
    }
    {
        Log.Info("Lasso Regression Test:");
        TFittingMultiRegressionLassoRegression regressionTest;
        regressionTest.Test(TEST_DATA_DIR"/AdvertisingForTestFitting.csv");
    }

}
