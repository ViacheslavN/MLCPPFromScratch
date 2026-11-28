#include "stdafx.h"
#include "PolynominalRegressionTest.h"
#include "SupervisedLib/LinearRegression/PolynomialRegression.h"
#include "DataPipelineLib/CSVFile.h"

#include "DataPipelineLib/Splitting/Splitting.h"
#include "EvaluationLib/Metrics/RegressionMetrics.h"
#include "log/logger.h"

void  PolynominalRegressionTest() {



    try
    {
        Log.Info("Polynominal Regression Test:");
        int maxDegger = 50;
        ML::data::ICSVFilePtr ptrFile =  ML::data::CCSVFile::Open(TEST_DATA_DIR"/poly.csv");
        ML::numerics::CMatrix X;
        ML::numerics::CVector Y;

        //  Log.Info("Creating matrix and vector... ");
        ptrFile->CreateMatrixDrop({"y"}, X);
        ptrFile->CreateVector("y", Y);
        ML::data::SSplitOptions options;
        options.shuffle = false;
        ML::data::TSplit<double, double> splitData =  ML::data::CSplitting::Split(X,Y, options);

        for (int deg = 2; deg < maxDegger; deg++) {


            ML::supervised::CPolynomialRegression  model(deg);

            model.Fit(splitData.train.x, splitData.train.y);
            ML::numerics::CVector y_pred = model.Predict(splitData.test.x);

            double MAE =  ML::evaluation::CRegressionMetrics::MAE(splitData.test.y,y_pred);
            double MSE =  ML::evaluation::CRegressionMetrics::MSE(splitData.test.y,y_pred);
            double RMSE =  ML::evaluation::CRegressionMetrics::RMSE(splitData.test.y,y_pred);
            double R2 =  ML::evaluation::CRegressionMetrics::R2(splitData.test.y,y_pred);

            Log.InfoT("Poly degree: {0}, MAE: {1}, MSE: {2}, RMSE: {3}, R2: {4}", deg,MAE,MSE,RMSE,R2);

        }
    }catch (std::exception& e) {
        std::cout << "Polynominal Regression: " << e.what() << std::endl;
    }

}
