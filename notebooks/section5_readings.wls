#!/usr/bin/env wolframscript
(* Prints the counts and ranges that Secs 5.2 and 5.3 of the paper quote.
   Usage: wolframscript -f section5_readings.wls <results dir> *)

resultsDir = $ScriptCommandLine[[2]];
Get[FileNameJoin[{DirectoryName[$InputFileName], "lib", #}]] & /@ {"style.wl", "section5.wl"};
KeyValueMap[Print[#1, ": ", #2] &, section5Readings[]];
