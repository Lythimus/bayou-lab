# Test A oracle for monitor-wind: runs openair on one data set and writes what it computed.
#
#   R_LIBS_USER=<openair cache library> Rscript oracle.R <out.json> <width> <ws_int> [synthetic-seed]
#
# Without a seed the data are openair's bundled `mydata`; with one, a seeded synthetic frame
# whose calm, missing and boundary hours exercise the comparison before the scored run.
# Every number written comes from an openair function, except the pollution-rose break points,
# which are the base-R expression openair evaluates internally (recorded so a break mismatch is
# scored on its own and not as a counting fault).

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: oracle.R <out.json> <width> <ws_int> [synthetic-seed]")
out <- args[[1]]
width <- as.numeric(args[[2]])
ws_int <- as.numeric(args[[3]])
seed <- if (length(args) >= 4) as.integer(args[[4]]) else NA

lib <- Sys.getenv("R_LIBS_USER")
suppressPackageStartupMessages(library(openair, lib.loc = c(lib, .libPaths())))
suppressPackageStartupMessages(library(jsonlite))

synthetic <- function(seed, n = 4000) {
  set.seed(seed)
  date <- as.POSIXct("2020-01-01", tz = "UTC") + 3600 * (seq_len(n) - 1)
  wd <- sample(seq(0, 360, by = 5), n, replace = TRUE)
  wd[sample(n, 20)] <- c(15, 45, 345, 360, 0)          # sector edges at width 30
  ws <- round(rgamma(n, shape = 2, rate = 0.6), 1)       # tenths: many whole numbers
  ws[sample(n, 120)] <- 0
  ws[sample(n, 40)] <- NA
  wd[sample(n, 80)] <- NA
  plume <- function(peak) cos((wd - peak) * pi / 180) * pmin(ws, 6) / 6
  nox <- round(exp(4 + 0.8 * plume(200) + rnorm(n, 0, 0.5)), 1)
  so2 <- pmax(round(exp(1 + 1.2 * plume(60) + rnorm(n, 0, 0.6)) - 1, 1), 0)
  nox[sample(n, 100)] <- NA
  so2[sample(n, 100)] <- NA
  data.frame(date = date, ws = ws, wd = wd, nox = nox, so2 = so2)
}

d <- if (is.na(seed)) as.data.frame(mydata) else synthetic(seed)
d <- d[, c("date", "ws", "wd", "nox", "so2")]

frame <- function(x) {
  x <- as.data.frame(x)
  x[] <- lapply(x, function(col) if (is.factor(col)) as.character(col) else col)
  x
}
pretty_breaks <- function(x) {
  unique(pretty(c(min(x, na.rm = TRUE), stats::quantile(x, probs = 0.9, na.rm = TRUE)), 6))
}

res <- list(
  openair_version = as.character(packageVersion("openair")),
  r_version = R.version.string,
  data = if (is.na(seed)) "mydata" else paste0("synthetic-", seed),
  width = width,
  ws_int = ws_int,
  session = paste(capture.output(sessionInfo()), collapse = "\n"),
  input = list(
    date = format(d$date, "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    ws = d$ws, wd = d$wd, nox = d$nox, so2 = d$so2
  ),
  wind_rose = frame(windRose(d, angle = width, ws.int = ws_int, plot = FALSE)$data),
  pollution_rose = list(), pollution_breaks = list(),
  percentile_rose = list(), polar_freq = list()
)
for (p in c("nox", "so2")) {
  res$pollution_rose[[p]] <- frame(pollutionRose(d, pollutant = p, angle = width,
                                                 plot = FALSE)$data)
  res$pollution_breaks[[p]] <- pretty_breaks(d[[p]])
  res$percentile_rose[[p]] <- frame(percentileRose(d, pollutant = p, plot = FALSE)$data)
  res$polar_freq[[p]] <- frame(polarFreq(d, pollutant = p, statistic = "mean",
                                         plot = FALSE)$data)
}
res$polar_freq[["frequency"]] <- frame(polarFreq(d, plot = FALSE)$data)
res$polar_plot <- list(
  mean = frame(polarPlot(d, pollutant = "nox", plot = FALSE)$data),
  cpf = frame(polarPlot(d, pollutant = "nox", statistic = "cpf", percentile = 90,
                        plot = FALSE)$data)
)

write_json(res, out, digits = NA, na = "null", dataframe = "columns", auto_unbox = TRUE)
cat("wrote", out, "\n")
