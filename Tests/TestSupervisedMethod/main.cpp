#include "stdafx.h"

#include "log/logger.h"
#include "../../CommonLib/log/ConsoleLogWriter.h"
#include "RegressionTest.h"
#include "FittingMulti-RegressionMode.h"
#include "PolynominalRegressionTest.h"

int main() {

    std::shared_ptr<CommonLib::IlogWriter> consoleLogger = std::make_shared<CommonLib::CConsoleLogWriter>();
    Log.InnitLog(std::shared_ptr<CommonLib::IlogLineFormat>(), consoleLogger);
    try {

        FittingMultiRegressionTestSimple();
        SimpleRegressionTest();
        PolynominalRegressionTest();

    }
    catch (std::exception& e) {
        std::cout << "Caught exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
