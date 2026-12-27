/* Tezdeki özellik hesabı (04_sure_ozellikleri.py) ve modellerin tarayıcıdaki karşılığı.
   Arayüzden bağımsızdır; doğrulaması test/dogrula.js içinde. */
(function (self) {
  'use strict';
  const f32 = Math.fround, RAD = Math.PI / 180;

  function km(a, b, c, d) {
    a *= RAD; b *= RAD; c *= RAD; d *= RAD;
    const q = Math.sin((c - a) / 2) ** 2 + Math.cos(a) * Math.cos(c) * Math.sin((d - b) / 2) ** 2;
    return 6371.0088 * 2 * Math.asin(Math.sqrt(Math.min(1, Math.max(0, q))));
  }

  /* Rotanın yola çıkmadan bilinen bilgisi */
  function rotaKur(v) {
    const K = v.kod.length, duraklar = Array.from({ length: K }, () => []);
    v.bolge.forEach((z, i) => { if (z >= 0) duraklar[z].push(i); });
    const ort = (d, s) => s.reduce((t, i) => t + d[i], 0) / s.length;
    const lat = duraklar.map(s => ort(v.lat, s)), lng = duraklar.map(s => ort(v.lng, s));
    const parca = v.kod.map(z => {
      const m = /^([A-Z])-(\d+)\.(\d+)([A-Z])$/.exec(z);
      return m ? { h: m[1], n: +m[2], m: +m[3], x: m[4].charCodeAt(0) } : { h: null, n: NaN, m: NaN, x: NaN };
    });
    return { v, K, N: v.bolge.length, duraklar, lat, lng, parca,
      sure: (i, j) => v.sure[i][j] / 10,
      depoKm: lat.map((y, k) => km(y, lng[k], v.lat[v.depo], v.lng[v.depo])) };
  }

  /* 1 = en küçük, eşitlikte en küçük sıra */
  const sira = (d, x) => isNaN(x) ? NaN : 1 + d.reduce((t, y) => t + (y < x ? 1 : 0), 0);

  /* gecmis: şimdiye kadar uğranan durakların sırası. Sonraki duraklar bu fonksiyona hiç verilmez. */
  function adaylar(r, gecmis) {
    const { v, K } = r, son = gecmis[gecmis.length - 1], cur = v.bolge[son];
    const bitti = new Uint8Array(r.N); gecmis.forEach(i => { bitti[i] = 1; });
    let j = gecmis.length;
    while (j > 0 && v.bolge[gecmis[j - 1]] === cur) j--;
    const gorulen = new Uint8Array(K);
    for (let i = 0; i < j; i++) if (v.bolge[gecmis[i]] >= 0) gorulen[v.bolge[gecmis[i]]] = 1;
    const gorulmeyen = K - 1 - gorulen.reduce((a, b) => a + b, 0) + gorulen[cur];
    const c = [];
    for (let k = 0; k < K; k++) {
      if (k === cur) continue;
      const s = r.duraklar[k], t = s.map(i => r.sure(son, i)), kal = t.filter((_, i) => !bitti[s[i]]);
      c.push({ z: k, tmin: Math.min(...t), tort: t.reduce((a, b) => a + b, 0) / t.length,
        kmin: kal.length ? Math.min(...kal) : NaN,
        kort: kal.length ? kal.reduce((a, b) => a + b, 0) / kal.length : NaN, n: s.length, kalan: kal.length });
    }
    const tm = c.map(a => a.tmin), km_ = c.map(a => a.kmin);
    const enT = Math.min(...tm), enK = Math.min(...km_.filter(x => !isNaN(x)));
    const p = r.parca[cur];
    return c.map(a => {
      const q = r.parca[a.z], h = p.h !== null && q.h === p.h, u = h && q.n === p.n, w = u && q.m === p.m;
      const o = { tt_min: a.tmin, tt_mean: a.tort, tt_min_rank: sira(tm, a.tmin), tt_min_gap: a.tmin - enT,
        tt_min_rem: a.kmin, tt_mean_rem: a.kort, tt_min_rem_rank: sira(km_, a.kmin), tt_min_rem_gap: a.kmin - enK,
        visited: gorulen[a.z], cand_n_stops: a.n, cand_n_remaining: a.kalan,
        geo_dist_km: km(r.lat[cur], r.lng[cur], r.lat[a.z], r.lng[a.z]), depot_dist_km: r.depoKm[a.z],
        zid_same_l1: +h, zid_same_l1n1: +u, zid_same_l1n1n2: +w,
        zid_d_n1: h ? Math.abs(q.n - p.n) : NaN, zid_d_n2: u ? Math.abs(q.m - p.m) : NaN,
        zid_d_l2: u ? Math.abs(q.x - p.x) : NaN, zid_rank_diff: a.z - cur,
        progress: (gecmis.length - 1) / (r.N - 1), n_unvisited_zones: gorulmeyen, n_candidates: K - 1 };
      return { z: a.z, o, x: Float32Array.from(v.ozellik, k => o[k]) };
    });
  }

  async function paketAc(b64) {
    const s0 = atob(b64), ham = new Uint8Array(s0.length);
    for (let i = 0; i < s0.length; i++) ham[i] = s0.charCodeAt(i);
    const buf = await new Response(new Blob([ham]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    const n0 = new Uint32Array(buf, 0, 1)[0], n = new Uint32Array(buf, 4, n0), top = n.reduce((a, b) => a + b, 0);
    let p = 4 + 4 * n0;
    const oz = new Uint8Array(buf, p, top); p += top + (4 - top % 4) % 4;
    const deger = new Float32Array(buf, p, top); p += 4 * top;
    const paketSag = new Uint32Array(buf, p), sag = new Uint32Array(top), bas = [];
    for (let t = 0, i = 0, s = 0; t < n0; t++) {
      bas.push(i);
      for (const son = i + n[t], b = i; i < son; i++) if (oz[i] !== 255) sag[i] = b + paketSag[s++];
    }
    return { oz, deger, sag, bas };
  }

  function agacTopla(m, x, xgb) {
    const { oz, deger, sag, bas } = m;
    let t = 0;
    for (let i of bas) {
      while (oz[i] !== 255) {
        const v = x[oz[i] & 31], sol = v !== v ? oz[i] > 31 : xgb ? v < deger[i] : v <= deger[i];
        i = sol ? i + 1 : sag[i];
      }
      t += deger[i];
    }
    return t;
  }
  const logit = p => { p = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(p / (1 - p)); };
  const sig = z => 1 / (1 + Math.exp(-z));

  /* Her model x -> log-odds. Sıralama olasılıkla aynıdır. */
  function modeller(v, rf, xgb) {
    const l = v.lr;
    const m = { LR: x => l.kat.reduce((t, k, i) => t + k * ((x[i] !== x[i] ? 0 : x[i]) - l.ort[i]) / l.olcek[i], l.sabit) };
    if (xgb) m.XGB = x => agacTopla(xgb, x, true);
    if (rf) m.RF = x => logit(agacTopla(rf, x, false) / rf.bas.length);
    return m;
  }

  /* Sıralı liste döndürür: en iyi aday başta. Yalnız teslimatı kalan bölgeler yarışır. */
  function sirala(yontem, ad, m) {
    const a = ad.filter(c => c.o.cand_n_remaining > 0);
    const puan = yontem === 'B2' ? c => -c.o.tt_min_rem
      : yontem === 'B3' ? c => -((c.o.zid_same_l1n1 ? 0 : 1e9) + (c.o.zid_same_l1n1 ? 1e5 * (c.o.zid_d_n2 + c.o.zid_d_l2) : 0) + c.o.tt_min_rem)
      : c => m[yontem](c.x);
    return a.map(c => ({ ...c, s: puan(c) })).sort((p, q) => q.s - p.s);
  }

  const GRUP = {
    yakin: ['tt_min', 'tt_mean', 'tt_min_rank', 'tt_min_gap', 'tt_min_rem', 'tt_mean_rem', 'tt_min_rem_rank', 'tt_min_rem_gap', 'geo_dist_km'],
    plan: ['zid_same_l1', 'zid_same_l1n1', 'zid_same_l1n1n2', 'zid_d_n1', 'zid_d_n2', 'zid_d_l2', 'zid_rank_diff'],
    is: ['visited', 'cand_n_stops', 'cand_n_remaining'],
    depo: ['depot_dist_km'],
  };
  /* Neden a, neden b değil: iki aday arasındaki puan farkını dört özellik grubuna böler (grup Shapley değeri,
     16 birleşimin tamamı hesaplanır). Payların toplamı tam olarak f(a) - f(b) eder. */
  function neden(v, f, a, b) {
    const ad = Object.keys(GRUP), ix = ad.map(g => GRUP[g].map(o => v.ozellik.indexOf(o))), n = ad.length, val = [];
    for (let s = 0; s < 1 << n; s++) {
      const x = Float32Array.from(b);
      ix.forEach((g, i) => { if (s >> i & 1) g.forEach(j => { x[j] = a[j]; }); });
      val.push(f(x));
    }
    const fak = [1, 1, 2, 6, 24], out = {};
    ad.forEach((g, i) => {
      let t = 0;
      for (let s = 0; s < 1 << n; s++) if (!(s >> i & 1)) {
        let k = 0; for (let q = s; q; q >>= 1) k += q & 1;
        t += fak[k] * fak[n - k - 1] / fak[n] * (val[s | 1 << i] - val[s]);
      }
      out[g] = t;
    });
    return { pay: out, fark: val[val.length - 1] - val[0] };
  }

  /* Kuryenin gerçek günü: bölge bölge. puanli = tezde ölçülen karar */
  function gercekAdimlar(r) {
    const b = [], z = r.v.bolge;
    for (let i = 1; i < r.N; i++) {
      const s = b[b.length - 1];
      if (s && z[i] >= 0 && s.z === z[i]) s.son = i; else b.push({ z: z[i], son: i });
    }
    const out = [];
    b.forEach((q, i) => {
      if (q.z < 0) return;
      const sonraki = b.slice(i + 1).find(y => y.z >= 0);
      if (sonraki) out.push({ z: q.z, son: q.son, hedef: sonraki.z,
        puanli: b[i + 1].z >= 0 && !(i && b[i - 1].z < 0) });
    });
    return out;
  }

  /* Elle kurulan sırada bölge içi: son duraktan başlayıp hep en yakın kalan teslimata */
  function bolgeyiGez(r, gecmis, z) {
    const g = gecmis.slice(), var_ = new Set(g), kal = r.duraklar[z].filter(i => !var_.has(i));
    while (kal.length) {
      const son = g[g.length - 1];
      let e = 0; kal.forEach((i, k) => { if (r.sure(son, i) < r.sure(son, kal[e])) e = k; });
      g.push(kal.splice(e, 1)[0]);
    }
    return g;
  }

  self.Cekirdek = { rotaKur, adaylar, paketAc, modeller, sirala, neden, gercekAdimlar, bolgeyiGez, sig, GRUP };
})(typeof self !== 'undefined' ? self : globalThis);
