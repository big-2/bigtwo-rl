set -e
mkdir -p run/scr
B=n:run/b512_30.net,n:run/b512_30.net,n:run/b512_30.net,n:run/b512_30.net,n:run/b512_30.net,s:40:0.06:0,rule,basic,n:run/n256_30.net
time ./target/release/fast gen $B 60000 555000 0.02 run/scr/hold.bin
for c in 0 1 2 3 4 5; do ./target/release/fast gen $B 200000 $((556000+c)) 0.02 run/scr/c$c.bin; done; echo gen done; date
python screen_variants.py base 1 & python screen_variants.py pass 1 & python screen_variants.py wide 2 & wait
