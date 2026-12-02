#include <gtest/gtest.h>

#include <sstream>

#include "view_probe.hpp"

TEST(KokkosViews, ValidatesManagedViewsAndStridedSubviews) {
    std::ostringstream errors;
    EXPECT_EQ(verify_native_views(errors), 0) << errors.str();
}
