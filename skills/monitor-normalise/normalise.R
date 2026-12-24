# Weather normalisation, breakpoints and the London check. Called by mnorm.py.
suppressMessages({library(ranger); library(jsonlite)})
args <- commandArgs(TRUE)

time_vars <- function(t, hourly = TRUE) {
  d <- data.frame(date_unix = as.numeric(t), day_julian = as.POSIXlt(t)$yday + 1,
                  weekday = as.POSIXlt(t)$wday)
  if (hourly) d$hour <- as.POSIXlt(t)$hour
  d
}

# Rows of `day_index` drawn as whole blocks of consecutive days, so a refit keeps or loses a spell
# of weather together.
block_rows <- function(day_index, block_days) {
  b <- (day_index - min(day_index)) %/% block_days
  rows <- split(seq_along(b), b)
  unlist(rows[sample.int(length(rows), replace = TRUE)], use.names = FALSE)
}

# Mean over `draws` weather rows for every time in `grid`; a data frame of day, refit, value.
refit_normalise <- function(d, grid, met, refits, trees, draws, block_days, threads, seed, hourly) {
  set.seed(seed)
  train <- cbind(value = d$value, time_vars(d$t, hourly), d[met])
  g <- time_vars(grid, hourly)
  day <- format(grid, "%Y-%m-%d")
  di <- as.integer(as.Date(d$t))
  r2 <- numeric(refits)
  out <- lapply(seq_len(refits), function(k) {
    idx <- block_rows(di, block_days)
    m <- ranger(value ~ ., data = train[idx, ], num.trees = trees, min.node.size = 5,
                num.threads = threads, seed = sample.int(.Machine$integer.max, 1), oob.error = FALSE)
    new <- g[rep(seq_len(nrow(g)), draws), , drop = FALSE]
    new <- cbind(new, d[sample.int(nrow(d), nrow(new), replace = TRUE), met, drop = FALSE])
    p <- predict(m, new, num.threads = threads)$predictions
    left <- setdiff(seq_len(nrow(d)), idx)
    r2[k] <<- cor(predict(m, train[left, ], num.threads = threads)$predictions, d$value[left])^2
    v <- tapply(p, rep(day, draws), mean)
    data.frame(day = names(v), refit = k, value = as.numeric(v))
  })
  list(daily = do.call(rbind, out), r2 = r2)
}

cmd <- args[1]
if (cmd == "versions") {
  lock <- fromJSON(args[2])$Packages
  cat(R.version.string, "\n")
  for (p in c("rmweather", "ranger", "strucchange", "jsonlite")) {
    have <- as.character(packageVersion(p))
    want <- lock[[p]]$Version
    same <- package_version(have) == package_version(want)
    cat(sprintf("%s %s%s\n", p, have, if (same) "" else paste0(" (renv.lock has ", want, ")")))
  }
} else if (cmd == "normalise") {
  d <- read.csv(args[2]); cfg <- fromJSON(args[3])
  d$t <- as.POSIXct(d$local, tz = "UTC")
  grid <- seq(as.POSIXct(cfg$start, tz = "UTC"), as.POSIXct(cfg$end, tz = "UTC") - 3600, by = "hour")
  r <- refit_normalise(d, grid, cfg$met, cfg$refits, cfg$trees, cfg$draws, cfg$block_days,
                       cfg$threads, cfg$seed, TRUE)
  write.csv(r$daily, args[4], row.names = FALSE)
  cat(sprintf("%d hours, %d refits; R2 on left-out weeks %.2f (%.2f to %.2f)\n", nrow(d), cfg$refits,
              median(r$r2), min(r$r2), max(r$r2)))
} else if (cmd == "breaks") {
  suppressMessages(library(strucchange))
  d <- read.csv(args[2])
  day <- as.Date(d$day)
  week <- min(day) + 7 * (as.integer(day - min(day)) %/% 7)
  v <- tapply(d$value, week, mean)
  n <- tapply(day, week, function(x) length(unique(x)))
  v <- v[n == 7]
  bp <- breakpoints(as.numeric(v) ~ 1, h = as.integer(args[3]))
  out <- list()
  if (!all(is.na(bp$breakpoints))) {
    ci <- confint(bp)$confint
    wk <- as.Date(names(v))
    # A break falls between two weeks; the date given is the first week of the new level.
    at <- function(i) format(wk[pmin(pmax(i + 1, 1), length(wk))])
    out <- lapply(seq_len(nrow(ci)), function(i)
      list(date = at(ci[i, 2]), lo = at(ci[i, 1]), hi = at(ci[i, 3])))
  }
  cat(toJSON(out, auto_unbox = TRUE))
} else if (cmd == "london") {
  suppressMessages({library(rmweather); library(dplyr)})
  met <- c("air_temp", "atmospheric_pressure", "rh", "wd", "ws")
  thr <- as.integer(args[3])
  res <- list()
  for (p in c("no2", "nox")) {
    x <- data_london %>% filter(variable == p) %>%
      select(date, value, all_of(met)) %>% as.data.frame()
    x <- x[complete.cases(x), ]
    x$t <- as.POSIXct(format(x$date, "%Y-%m-%d"), tz = "UTC")
    grid <- seq(min(x$t), max(x$t), by = "day")
    ours <- refit_normalise(x, grid, met, 50, 300, 10, 7, thr, 20261224, FALSE)$daily
    ours <- aggregate(value ~ day, ours, median)
    set.seed(20261224)
    prep <- rmw_prepare_data(tibble::as_tibble(x[c("date", "value", met)]), na.rm = TRUE)
    theirs <- rmw_do_all(prep, variables = c("date_unix", "day_julian", "weekday", met),
                         n_trees = 300, n_samples = 100, n_cores = thr, verbose = FALSE)$normalised
    names(theirs)[names(theirs) == "value_predict"] <- "rmweather"
    theirs$day <- format(theirs$date, "%Y-%m-%d")
    m <- merge(ours, theirs[c("day", "rmweather")], by = "day")
    m$pollutant <- p
    res[[p]] <- m
    yr <- substr(m$day, 1, 4)
    cat(p, "\n")
    print(round(cbind(ours = tapply(m$value, yr, mean), rmweather = tapply(m$rmweather, yr, mean)), 1))
    cat(sprintf("correlation of the two daily series: %.3f\n", cor(m$value, m$rmweather)))
  }
  out <- do.call(rbind, res)
  write.csv(out, file.path(args[2], "london.csv"), row.names = FALSE)
  png(file.path(args[2], "london.png"), 1100, 800, res = 110)
  par(mfrow = c(2, 1), mar = c(3, 4, 2, 1))
  for (p in names(res)) {
    # Weekday is not resampled, so daily lines swing within each week and hide the trend.
    day <- as.Date(res[[p]]$day)
    w <- aggregate(res[[p]][c("value", "rmweather")], list(week = as.Date(cut(day, "week"))), mean)
    plot(w$week, w$rmweather, type = "l", lwd = 4, col = "grey70", xlab = "", ylab = "ug/m3",
         main = paste("Weekly mean, normalised", toupper(p), "- grey rmweather, blue this skill"))
    lines(w$week, w$value, col = "#1f5fa8")
  }
  invisible(dev.off())
} else stop("unknown command ", cmd)
