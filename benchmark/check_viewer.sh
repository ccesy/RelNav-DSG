#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp results/Go2对比实验.html "$dir/test.html"
cat >> "$dir/test.html" <<'JS'
<script>
let count=0;
for (const btn of document.querySelectorAll('nav button')){
  btn.click();
  for(const mode of ['1','2']){
    el('kind').value=mode;
    el('kind').dispatchEvent(new Event('change'));
    if (el('title').textContent===btn.textContent && el('rows').children.length===5 &&
        el('chart').querySelectorAll('path[stroke-width]').length===5 &&
        !el('chart').innerHTML.includes('NaN') && !el('guide').textContent.includes('暂无')) count++;
  }
}
el('kind').value='1';
el('blong').click();
document.body.dataset.passed=count;
</script>
JS
/opt/microsoft/msedge/msedge --headless --disable-gpu --disable-background-networking --no-first-run --disable-features=msEdgeFirstRunExperience --user-data-dir="$dir" --window-size=1240,1140 --screenshot="$PWD/viewer-check.png" --dump-dom "file://$dir/test.html" >"$dir/dom" 2>viewer-check.log
grep -q '<tbody id="rows"><tr>' "$dir/dom"
grep -q '<path stroke=' "$dir/dom"
grep -q 'data-passed="18"' "$dir/dom"
echo '9 cases × 2 charts OK'
