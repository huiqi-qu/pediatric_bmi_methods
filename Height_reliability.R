library(data.table)

make_groups <- function(x) {
    x <- copy(as.data.table(x))
    x[, age_bin := cut(age_years, breaks=c(2,5,8,11,14,17,20), right=FALSE)]
    x[, gap_bin := cut(gap_days, breaks=c(0,30,90,180,365,730))]
    x
}

# Calibration residuals from independent individuals.
calibrate_height <- function(cal) {
    cal <- make_groups(cal)
    stopifnot(!anyNA(cal$age_bin), !anyNA(cal$gap_bin),
              all(is.finite(cal$height_error)))
    cal[, .(sigma=max(0.5, median(abs(height_error))/0.67449),
            N_calibration=.N), by=.(age_bin, gap_bin)]
}

# Observed and predicted heights are in centimeters.
height_reliability <- function(test, scales) {
    test <- merge(make_groups(test), scales,
                  by=c("age_bin", "gap_bin"), all.x=TRUE)
    stopifnot(all(is.finite(test$sigma)), all(test$sigma > 0))
    test[, residual := visit_height_cm - height_predicted]
    test[, likelihood_in := dnorm(residual, mean=0, sd=sigma)]
    test[, likelihood_out := dnorm(residual, mean=0, sd=sqrt(sigma^2 + 15^2))]
    prior <- 0.02
    test[, posterior_error := prior * likelihood_out /
             (prior * likelihood_out + (1-prior) * likelihood_in)]
    # Initial threshold based on Gilhool's earlier work.
    test[, Bayesian_flag := posterior_error > 0.68]
    test
}
