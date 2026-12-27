/* Tarayıcıdaki hesap tezdekiyle aynı mı: özellikler, model puanları, ilk tercihler ve pay toplamı.
   Çalıştırma: node dogrula.js <veri klasörü>  (klasörde rota.js, rf.js, xgb.js, beklenen.json) */
const fs = require('fs'), path = require('path'), d = path.resolve(process.argv[2] || path.join(__dirname, '../veri'));
global.self = global;
require('../cekirdek.js'); for (const x of ['rota', 'rf', 'xgb']) require(path.join(d, x + '.js'));
const C = global.Cekirdek, V = global.VERI, bekHepsi = JSON.parse(fs.readFileSync(path.join(process.argv[2] ? d : __dirname, 'beklenen.json')));
(async () => {
  const m = C.modeller(V, await C.paketAc(global.RF_PAKET), await C.paketAc(global.XGB_PAKET));
  if (V.rotalar.length !== bekHepsi.length) throw Error('rota sayısı');
  let kotu = 0;
  V.rotalar.forEach((rt, q) => { if (!rota({ ...V, ...rt }, m, bekHepsi[q])) kotu++; });
  console.log(kotu ? 'UYUŞMUYOR' : 'TAMAM'); process.exit(kotu ? 1 : 0);
})();

function rota(v, m, bek) {
  const r = C.rotaKur(v);
  const ad = C.gercekAdimlar(r).filter(a => a.puanli);
  if (ad.length !== bek.length) throw Error('adım sayısı ' + ad.length + ' / ' + bek.length);
  let fo = 0, fp = { LR: 0, RF: 0, XGB: 0 }, pay = 0, dogru = {}, bekD = {}, esit = 0;
  ad.forEach((a, i) => {
    const c = C.adaylar(r, Array.from({ length: a.son + 1 }, (_, k) => k)), b = bek[i].aday;
    const kal = c.filter(x => x.o.cand_n_remaining > 0);
    if (kal.length !== b.length) throw Error('aday sayısı, adım ' + i);
    for (const y of b) {
      const x = kal.find(q => v.kod[q.z] === y.candidate_zone);
      if (y.label !== +(x.z === a.hedef)) throw Error('etiket, adım ' + i);
      v.ozellik.forEach((o, j) => {
        const p = y[o], q = x.x[j];
        if ((p === null) !== (q !== q)) throw Error('eksik değer ' + o);
        if (p !== null) fo = Math.max(fo, Math.abs(p - q) / (1 + Math.abs(p)));
      });
      for (const k in fp) fp[k] = Math.max(fp[k], Math.abs(C.sig(m[k](x.x)) + y['skor_' + k]));
    }
    for (const k of ['B2', 'B3', 'LR', 'RF', 'XGB']) {
      const s = C.sirala(k, c, m); dogru[k] = (dogru[k] || 0) + (s[0].z === a.hedef);
      const en = Math.min(...b.map(y => y['skor_' + k])), ilk = b.filter(y => y['skor_' + k] === en);
      if (ilk.length > 1) esit++;
      bekD[k] = (bekD[k] || 0) + ilk.reduce((t, y) => t + y.label, 0) / ilk.length;
      if (m[k] && s.length > 1) { const n = C.neden(v, m[k], s[0].x, s[1].x);
        pay = Math.max(pay, Math.abs(Object.values(n.pay).reduce((t, y) => t + y, 0) - (s[0].s - s[1].s))); }
    }
  });
  console.log(v.sehir, { adim: ad.length, ozellikFarki: fo, puanFarki: fp, dogru, tezdeki: bekD, esitlik: esit, payFarki: pay });
  return fo <= 1e-5 && Math.max(...Object.values(fp)) <= 1e-5 && pay <= 1e-6 && JSON.stringify(dogru) === JSON.stringify(bekD);
}
