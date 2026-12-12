#!/bin/bash
# 在 A3 上打包 a3_final.txt 里 124 个 TimesNet 任务的结果（不含 .pth）；先查齐全
cd /data/TSA/results; L=/tmp/a3_tn_paths.txt; : > $L; bad=0
while read n; do
  r=${n#chfull_}; ds=${r%%_*}; r=${r#*_}; ch=${r%_TIMESNET_*}; s=${r##*_s}; t=$ds/TIMESNET/seed$s/$ch
  for m in NoTTA M2N2 CANDI TAFAS; do echo $m/$t; echo strict_tn/$m/$t; done >> $L; echo A1/B5_19_evid/$t >> $L
  for f in strict_tn/TAFAS/$t/alpha5.0 strict_tn/M2N2/$t/alpha5.0 strict_tn/CANDI/$t/alpha5.0 strict_tn/NoTTA/$t/test_scores.npy A1/B5_19_evid/$t/export.npz TAFAS/$t/alpha5.0; do
    [ -e $f ] || { echo MISSING $f; bad=$((bad+1)); }; done
done < /data/TSA/诊断/2612121029_MSL_SMAP全通道MLP/a3_final.txt
echo paths $(wc -l < $L) missing $bad
tar czf /data/TSA/a3_tn_results.tgz --exclude='*.pth' -T $L && md5sum /data/TSA/a3_tn_results.tgz && ls -la /data/TSA/a3_tn_results.tgz
