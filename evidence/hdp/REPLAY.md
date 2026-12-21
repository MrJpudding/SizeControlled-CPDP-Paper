# Replaying the implementation comparison

## Offline reproduction
From evidence/ run python -B native44.py. No Git, Java, network or training data are needed for this step. The output includes the four-stage table and the following CSVs.

* native44_index.csv is the frozen edge map for all 2,916 transfers. The edge ID is the zero-based position in ks_edges42.csv. Attribute m0 is the first retained numeric metric, with subsequent names assigned in column order. Matching strings include the original KS values. Missing matches have no probability array. The digest column identifies the full release-level refit cache used to recover the adapted ranks.
* native44.npz contains author-code positive probabilities p<ID> for the 1,645 available edges and twice the adapted midranks k<ID> on all 2,916 edges. All vectors use the existing positive-LOC module row order. The offline check verifies adapted ranks against the previously bundled pair endpoints.
* native44_edges.csv reports both implementations on each common edge. native44_releases.csv reports both aggregation orders and the adapted all-source reference. native44_summary.csv reports four-stage estimates and differences. native44_parents.csv and native44_checks.csv report the parent values, paired difference between gaps, reference comparisons and sensitivity to parent support. Changes in coverage and protocol are post-hoc. The summary intervals condition on this source library. The comparison with the locked target-only and random rules uses stage C from decomposition.csv, never the eligible-pool scores.
* Uniform single-source performance averages source concordances, giving one vote per available source release. The ensemble uses sums of exact doubled midranks, then scores that ordering. Target releases are averaged within parent before giving equal weight to each target parent. Shorter or longer file order has no effect on the half-credit rule. Bootstrap intervals are percentile intervals from 50,000 draws of 39 parents, seed 42. All contrasts use paired draws. No multiplicity claim is made.

## Optional fitting from external inputs

Work on copies. Place a copy of this hdp directory under a fresh working directory alongside hdp_original, native_lib and native_classes. Keep the original evidence directory intact. Obtain the author repository https://github.com/lifove/HDP at 9f0ae35b1c94041ffc5b0518c96a914496d964e7. The author appendix https://lifove.github.io/hdp/ identifies the Gain Ratio and KS 0.05 setting. We used the experiment configuration, not the Significance default in a different CLI path. The original appendix used Commons Math 3.3. The repository build specifies 3.6.1. This study uses the latter. No upstream code has been edited.

Use JDK 8 (tested with 1.8.0_152). Put the jars listed in libraries.sha256 in native_lib and verify their SHA-256 values. Use Maven Central coordinates below.

    commons-cli:commons-cli:1.3.1
    nz.ac.waikato.cms.weka:weka-dev:3.7.9
    nz.ac.waikato.cms.weka:chiSquaredAttributeEval:1.0.4
    nz.ac.waikato.cms.weka:probabilisticSignificanceAE:1.0.2
    org.apache.commons:commons-math3:3.6.1
    net.sf.squirrel-sql.thirdparty-non-maven:java-cup:0.11a
    org.pentaho.pentaho-commons:pentaho-package-manager:1.0.6

From hdp/ run the following in PowerShell. The directory $ev is a disposable copy of evidence/, $raw contains the 75 original tables in family subdirectories, and $cache contains the per-target NPZ files produced by refit25.py. First reproduce adapted ranks with that existing procedure if necessary. These raw inputs and third-party binaries are not redistributed.

    $cp = '.;../native_classes;../native_lib/*'
    $src = Get-ChildItem ../hdp_original/src/main -Recurse -Filter *.java | ForEach-Object FullName
    javac -proc:none -encoding UTF-8 -cp '../native_lib/*' -d ../native_classes $src
    javac -proc:none -cp $cp Native44.java
    java -cp $cp Native44 demo
    python -B prepare.py $raw $ev data
    python -B run.py java
    java -Dflip=true -Xmx800m -XX:+UseSerialGC -cp $cp Native44 flip 0 1
    python -B freeze.py $ev $cache

Check both Java workers exit with zero and logs are empty. The sample ARFFs exercise the original Weka classifier and an instrumented subclass that captures probabilities without changing fitting or prediction. The first twelve edge IDs are checked the same way whenever a match exists. The equality check uses the Runner's returned string on placeholder labels, not its accuracy as research evidence. Author Runner requires class values for its reporting branch. The adapter supplies alternating dummy target classes and asserts the class is missing at classification. The second full traversal reverses every dummy class and uses a single outer process. freeze.py requires identical match lists and byte-identical predictions. Evaluation uses the true frozen labels only after scoring. A release may act as a labeled source for a different target. The code never uses a target's labels for its own feature selection, fitting or transfer choice.

The source selector and matcher are MetricSelector(GainRatio) and MetricMatcher from the authors, operating on the benchmark's cleaned numeric matrices with the designated LOC field removed. No additional source standardization precedes KS. The selected source is passed to Runner.doHDP with FeatureSelectors.None to avoid selecting twice. Weka Logistic provides per-module probabilities. The target folds, original projects and publication-wide experiment grid were not recreated. No fallback is applied to author-code failures to match. A separate branch, the existing adapted KS, uses correlation selection, standardized columns, a two-match fallback and its existing classifier settings. The cross-implementation contrast cannot isolate any one of these changes.
