# One WRTDS trend with a block bootstrap. Called by rsulf.py: Rscript wrtds.R <job folder>.
suppressMessages({library(EGRET); library(EGRETci)})
want <- c(EGRET = "3.0.12", EGRETci = "2.0.5")
for (p in names(want)) if (packageVersion(p) != want[[p]])
  stop(p, " is ", packageVersion(p), ", but the tests used ", want[[p]])
# EGRETci skips a resample whose fit fails, but stops altogether when a fit comes back empty (NA). Skip those too;
# `good` in out.csv counts the resamples kept.
boot1 <- getFromNamespace("single_boot_run", "EGRETci")
assignInNamespace("single_boot_run", ns = "EGRETci", value = function(...)
  tryCatch(boot1(...), error = function(e)
    if (grepl("'pConc' not found", conditionMessage(e), fixed = TRUE)) list() else stop(e)))
job <- commandArgs(TRUE)[1]
if (job == "versions") { cat("EGRET 3.0.12, EGRETci 2.0.5,", R.version.string, "\n"); quit() }
f <- function(n) file.path(job, n)
cfg <- read.csv(f("job.csv")); s <- read.csv(f("sample.csv")); q <- read.csv(f("daily.csv"))

Daily <- populateDaily(data.frame(dateTime = as.Date(q$date), value = q$q, code = ""), 35.314667, verbose = FALSE)
Daily$Julian <- as.integer(Daily$Julian)
Sample <- populateSampleColumns(data.frame(dateTime = as.Date(s$date), ConcLow = s$low, ConcHigh = s$high, Uncen = s$detected))
Daily <- Daily[Daily$waterYear >= min(Sample$waterYear) & Daily$waterYear <= max(Sample$waterYear), ]
info <- data.frame(param.units = "mg/L", shortName = "site", paramShortName = "sulfate", drainSqKm = 1, paStart = 10, paLong = 12)
e <- mergeReport(info, Daily, Sample, verbose = FALSE)
quiet <- function(x) { capture.output(v <- suppressMessages(x)); v }
e <- quiet(setUpEstimation(e, windowY = 7, windowQ = 2, windowS = 0.5, minNumObs = 100, minNumUncen = 50,
                           edgeAdjust = TRUE, verbose = FALSE))
p <- quiet(runPairs(e, cfg$y1, cfg$y2, windowSide = 10, verbose = FALSE))
b <- quiet(runPairsBoot(e, p, nBoot = cfg$nboot, blockLength = 200))
o <- b$bootOut
pct <- function(x, base) 100 * x / base
write.csv(data.frame(conc = b$pConc, load = b$pFlux), f("boot.csv"), row.names = FALSE)
# Written last: its presence marks the run as finished.
write.csv(data.frame(what = c("conc", "load"), est = c(pct(o$estC, o$baseConc), pct(o$estF, o$baseFlux)),
                     lo = c(pct(o$lowC, o$baseConc), pct(o$lowF, o$baseFlux)),
                     hi = c(pct(o$upC, o$baseConc), pct(o$upF, o$baseFlux)),
                     base = c(o$baseConc, o$baseFlux), good = o$nBootGood, n = nrow(e$Sample)),
          f("out.csv"), row.names = FALSE)
