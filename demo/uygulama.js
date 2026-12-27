/* Arayüz. Hesapların hepsi cekirdek.js'te. */
(() => {
  'use strict';
  const C = Cekirdek, $ = i => document.getElementById(i);
  const YON = [
    { k: 'XGB', ad: 'XGBoost', ne: 'Her yeni karar ağacı öncekilerin hatasını düzeltir' },
    { k: 'RF', ad: 'Random Forest', ne: '200 karar ağacının ortak görüşü' },
    { k: 'LR', ad: 'Lojistik regresyon', ne: 'Bütün etkenleri tek bir puanda toplar' },
    { k: 'B3', ad: 'Komşu kod kuralı', ne: 'Şirketin planında yan yana olan bölgeye gider' },
    { k: 'B2', ad: 'En yakın bölge kuralı', ne: 'Hep süre olarak en yakın bölgeye gider' }];
  const KURAL = { B2: 1, B3: 1 };
  /* Seçili rota. rotaAc hepsini birlikte değiştirir. */
  const ROTALAR = VERI.rotalar.map(q => ({ ...VERI, ...q })), durumlar = ROTALAR.map(() => ({ adim: 0, acik: false, kur: null, bellek: new Map() }));
  let ri = -1, v = ROTALAR[0], r, ADIM, KURYE, kutle, bellek;
  const b = z => 'Bölge ' + v.no[z];
  const say = (x, n = 1) => x.toFixed(n).replace('.', ',');
  const sure = s => s < 90 ? Math.round(s) + ' sn' : say(s / 60) + ' dk';

  /* Sayıya gelen ek: Bölge 9’u, Bölge 14’e */
  const EKI = { 1: ['i', 'e', 'den'], 2: ['yi', 'ye', 'den'], 3: ['ü', 'e', 'ten'], 4: ['ü', 'e', 'ten'], 5: ['i', 'e', 'ten'], 6: ['yı', 'ya', 'dan'], 7: ['yi', 'ye', 'den'], 8: ['i', 'e', 'den'], 9: ['u', 'a', 'dan'], 10: ['u', 'a', 'dan'], 20: ['yi', 'ye', 'den'], 30: ['u', 'a', 'dan'], 40: ['ı', 'a', 'tan'] };
  const ek = (z, i) => { const n = v.no[z]; return `<b>${b(z)}</b>’${EKI[n % 10 || n][i]}`; };
  const i_ = k => `<button class="bi" data-b="${k}" aria-label="Bu ne?">i</button>`;
  const BIL = {
    genel: ['Bu demo ne yapıyor?', 'Gerçek bir teslimat gününü oynatıyor. Kurye bir bölgeyi bitirince beş yöntem sıradaki bölgeyi tahmin ediyor. Sonra kuryenin gerçekte nereye gittiğine bakıyoruz.'],
    rota: ['Rotalar', 'Üçü de modellerin daha önce görmediği gerçek teslimat günleri. Birinden diğerine geçince kaldığın yer saklanır. Tek bir gün şansa açık, yöntemleri karşılaştırırken “Testte bildiği” sayısına bak.'],
    harita: ['Harita', 'Her parça bir teslimat bölgesi, noktalar teslimat yapılacak yerler. Numaralar yalnız ad, sırayı göstermez. Bir bölgeye tıklarsan kaç teslimat kaldığını görürsün.'],
    adim: ['Adımlar', 'Her kutu kuryenin bir seçimi. Yeşil: seçili yöntem bildi. Kırmızı: bilemedi. Gri: henüz gelinmedi ya da puanlanmadı. Bir kutuya tıklayıp o ana gidebilirsin.'],
    secimler: ['Seçimlerin', 'Her kutu senin bir seçimin. Yeşil: seçili yöntem bunu bildi. Kırmızı: başka yer bekliyordu. İlk seçim tahmin edilmiyor.'],
    rotada: ['Bu rotada bildiği', 'Yöntemin bu teslimat gününde, şu ana kadarki doğru tahmin sayısı. 7 / 9, dokuz seçimden yedisini bildi demek.'],
    seni: ['Seni bildiği', 'Yöntemin senin seçimlerinden kaçını doğru tahmin ettiği.'],
    testte: ['Testte bildiği', `Modellerin daha önce görmediği ${v.genel_n[1].toLocaleString('tr-TR')} teslimat gününde doğru tahmin oranı. Yöntemleri karşılaştırırken asıl bakılacak sayı bu.`],
    neden: ['Bu çubuklar ne?', 'Modelin ilk iki adayı karşılaştırılıyor. Turuncu çubuk, o etkenin modelin seçtiği bölgeyi desteklediğini gösterir. Gri çubuk ikinci adayı destekler. Uzun çubuk daha etkili demek.'],
    yakin: ['Yakınlık', 'Kuryenin olduğu yerden o bölgeye tahmini araç süresi ve uzaklık.'],
    plan: ['Şirket planı', 'Amazon her bölgeye bir kod vermiş, örneğin B-12.3C. Kodları benzeyen bölgeler planda birbirine yakın sayılır.'],
    is: ['Kalan iş', 'Bölgede kaç teslimat olduğu, kaçının kaldığı ve kuryenin oraya daha önce uğrayıp uğramadığı.'],
    depo: ['Depoya uzaklık', 'Bölgenin, kuryenin sabah yola çıktığı depoya uzaklığı.'],
    puan: ['Puan', 'Modelin bir bölgeye verdiği 0 ile 100 arası değer. Yüksek olan öne geçer. Farklı modellerin puanları birbiriyle karşılaştırılmaz.'],
    komsu: ['Planda', 'Şirketin kodlarına göre yakınlık. Komşu: kodu şu anki bölgenin hemen yanında. Uzak: aynı grupta ama kodu daha uzak. Başka grup: planda ayrı bir parça.'],
    toplam: ['Yol süresi nasıl hesaplandı?', 'Depodan çıkıp depoya dönene kadar veri setindeki tahmini araç süreleri toplandı. İki sırada da bölgelerin içi aynı kuralla, hep en yakın durağa gidilerek gezildi. Teslimat için harcanan süre yok.'],
    XGB: ['XGBoost', 'Bir yapay zekâ modeli. Binlerce geçmiş teslimattan öğrendi. Küçük karar ağaçları kurar, her yeni ağaç öncekilerin hatasını düzeltir.'],
    RF: ['Random Forest', 'Bir yapay zekâ modeli. 200 ayrı karar ağacı kurar, hepsinin ortalamasını alır.'],
    LR: ['Lojistik regresyon', 'En basit model. Her etkene bir ağırlık verir ve hepsini tek puanda toplar.'],
    B3: ['Komşu kod kuralı', 'Yapay zekâ değil, sabit bir kural. Şirketin planında kodu en yakın olan bölgeyi seçer.'],
    B2: ['En yakın bölge kuralı', 'Yapay zekâ değil, sabit bir kural. Her zaman yol süresi en kısa olan bölgeyi seçer.'],
  };
  /* Düğmelerin ne yaptığı: fareyle üstüne gelince, telefonda köşedeki ? işaretine dokununca */
  const NE = {
    izle: { geri: 'Bir önceki ana döner.', ileri: 'Önce kuryenin gerçekte nereye gittiğini gösterir, sonra sıradaki adıma geçer.', oynat: 'Günü kendi kendine ilerletir. Tekrar basınca durur.',
      sifir: 'Günün ilk adımına döner.', devral: 'Bu andan sonrasını sen seçersin. Kurye buraya kadar gelmiş sayılır.' },
    kur: { geri: 'Son seçimini siler. Sıfırladıysan rotanı geri getirir.', sifir: 'Rotanı temizler, depodan yeniden başlarsın.' } };
  const SORU = '<span class="sr" aria-hidden="true">?</span>';
  const cip = z => `<span class="cip">${b(z)}</span>`;

  let model = C.modeller(v), mod = 'izle', adim = 0, acik = false, yon = 'XGB', oyna = 0, hata = '';
  let kur = null;                                 // { gecmis, bolgeler, karne: [{z, tahmin}], mesaj }

  /* Bir karar anında bütün yöntemlerin sıralaması */
  function tahmin(gecmis) {
    const a = gecmis.join();
    if (!bellek.has(a)) bellek.set(a, { ad: C.adaylar(r, gecmis), s: {} });
    const t = bellek.get(a);
    for (const { k } of YON) if (!t.s[k] && (KURAL[k] || model[k])) t.s[k] = C.sirala(k, t.ad, model);
    return t.s;
  }
  const gecmisN = son => Array.from({ length: son + 1 }, (_, i) => i);
  const simdiki = () => mod === 'izle' ? gecmisN(ADIM[adim].son) : kur.gecmis;

  /* ---------- Harita ---------- */
  const svg = $('harita');
  function haritaKur() {
    const P = v.xy.filter((_, i) => i !== v.depo), xs = P.map(p => p[0]), ys = P.map(p => p[1]);
    const kut = { x: Math.min(...xs) - 170, y: Math.min(...ys) - 170, X: Math.max(...xs) + 170, Y: Math.max(...ys) + 170 };
    svg.setAttribute('viewBox', `${kut.x} ${kut.y} ${kut.X - kut.x} ${kut.Y - kut.y}`);
    svg.innerHTML = v.alan.map((a, z) => `<g class="bolge" data-z="${z}" tabindex="0" role="button"><path d="${a.d}"/></g>`).join('')
      + v.xy.map((p, i) => i === v.depo ? '' : `<circle class="nokta" cx="${p[0]}" cy="${p[1]}" r="12"/>`).join('')
      + '<marker id="uc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M0 0L10 5L0 10z" class="ucu"/></marker>'
      + '<path class="ger" id="ger"/>' + v.alan.map((a, z) => `<text class="no" id="t${z}" x="${a.x}" y="${a.y}">${v.no[z]}</text><text class="dk" id="d${z}" x="${a.x}" y="${a.y + 100}"></text>`).join('') + '<path class="iz" id="iz"/>'
      + '<path class="ok1" id="ok1" marker-end="url(#uc)"/>'
      + '<g class="arac" id="arac"><circle r="98"/><path d="M-56-32H12V28H-56zM20-14H42L58 6V28H20z"/><circle class="t" cx="-30" cy="34" r="16"/><circle class="t" cx="34" cy="34" r="16"/></g>';
    kutle = [...svg.querySelectorAll('.bolge[data-z]')];
  }
  const bas = z => mod === 'izle' ? bilgi(z) : sec(z);
  svg.addEventListener('click', e => { const g = e.target.closest('.bolge[data-z]'); if (g) bas(+g.dataset.z); });
  svg.addEventListener('keydown', e => { const g = e.target.closest('.bolge[data-z]'); if (g && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); bas(+g.dataset.z); } });

  let bilgiZ = -1;
  function bilgi(z) { bilgiZ = bilgiZ === z ? -1 : z; ciz(); }

  function haritaCiz(gecmis, secim, gercek, oner) {
    const son = gecmis.length ? gecmis[gecmis.length - 1] : -1, cur = son >= 0 ? v.bolge[son] : -1, g = new Set(gecmis);
    kutle.forEach((e, z) => {
      const kalan = r.duraklar[z].filter(i => !g.has(i)).length, d = z === cur ? 'simdi' : z === secim ? 'tahmin' : !kalan ? 'bitti' : !oner ? 'acik' : `acik ${oner.has(z) ? 'yakin' : 'uzak'}${oner.get(z)?.plan === 'komşu' ? ' komsu' : ''}`;
      $('d' + z).textContent = oner && cur >= 0 && oner.has(z) ? kisa(oner.get(z).sn) : '';
      e.setAttribute('class', `bolge ${d}${mod === 'kur' && (!kalan || z === cur) ? ' kapali' : ''}`);
      $('t' + z).setAttribute('class', 'no ' + d);
      e.setAttribute('aria-label', `${b(z)}, ${z === cur ? 'kurye burada' : kalan ? kalan + ' teslimat kaldı' : 'bitti'}`);
    });
    svg.querySelectorAll('.nokta').forEach((e, i) => e.classList.toggle('v', g.has(i < v.depo ? i : i + 1)));
    $('iz').setAttribute('d', oner !== null && kur && mod === 'kur' && kur.sira.length > 1 ? 'M' + kur.sira.map(z => `${v.alan[z].x} ${v.alan[z].y}`).join('L') : 'M0 0');
    $('ger').style.display = $('ok1').style.display = gercek >= 0 ? '' : 'none';
    $('arac').style.display = cur >= 0 ? '' : 'none';
    if (cur < 0) return;
    const p = v.alan[cur];
    $('arac').style.transform = `translate(${p.x}px,${p.y}px)`;
    if (gercek >= 0) {
      const q = v.alan[gercek], L = Math.hypot(q.x - p.x, q.y - p.y) || 1, ux = (q.x - p.x) / L, uy = (q.y - p.y) / L;
      $('ger').setAttribute('d', q.d);
      $('ok1').setAttribute('d', `M${p.x + ux * 100} ${p.y + uy * 100}L${q.x - ux * 90} ${q.y - uy * 90}`);
    }
  }

  /* ---------- Neden ---------- */
  const PAY = { yakin: 'Yakınlık', plan: 'Şirket planı', is: 'Kalan iş', depo: 'Depoya uzaklık' };
  /* Olgu cümlesi yalnız iki bölgenin gerçek değerleri o yönü doğruluyorsa kurulur */
  function olgu(g, a, k) {
    const A = a.o, B = k.o, na = b(a.z), nk = b(k.z);
    if (g === 'yakin') return A.tt_min_rem < B.tt_min_rem ? `${na} kuryeye daha yakın (${sure(A.tt_min_rem)}, ${nk} ise ${sure(B.tt_min_rem)})` : '';
    if (g === 'plan') {
      if (A.zid_same_l1n1 && !B.zid_same_l1n1) return `${na} şirketin planında kuryenin şu anki bölgesiyle aynı grupta, ${nk} başka grupta`;
      const f = c => c.zid_d_n2 + c.zid_d_l2;
      return A.zid_same_l1n1 && B.zid_same_l1n1 && f(A) < f(B) ? `${na} şirketin planında kuryenin şu anki yerine daha yakın` : '';
    }
    if (g === 'is') return A.cand_n_remaining !== B.cand_n_remaining ? `${na} için ${A.cand_n_remaining}, ${nk} için ${B.cand_n_remaining} teslimat kaldı` : '';
    return `${na} depoya ${say(A.depot_dist_km)} km, ${nk} ${say(B.depot_dist_km)} km uzakta`;
  }
  const ETK = { yakin: 'yakınlık', plan: 'şirket planı', is: 'kalan iş', depo: 'depoya uzaklık' };

  function nedenCiz(s) {
    const e = $('neden'), y = YON.find(q => q.k === yon), L = s && s[yon];
    if (!s) { e.innerHTML = '<h2>Neden?</h2><p class="soft">İlk bölgeyi seçince yöntemlerin nedeni burada görünür.</p>'; return; }
    if (!L) { e.innerHTML = `<h2>${y.ad}</h2><p class="soft">${hata || 'Model yükleniyor.'}</p>`; return; }
    const [a, k] = L, bas = `<h2>${y.ad} neden ${b(a.z)} dedi? ${i_(yon)}</h2>`;
    if (!k) { e.innerHTML = bas + '<p>Teslimatı kalan başka bölge yok.</p>'; return; }
    if (yon === 'B2') { e.innerHTML = bas + `<p>Bu kural yalnız süreye bakar. ${b(a.z)} ${sure(a.o.tt_min_rem)} uzakta ve kalanların en yakını. İkinci sırada ${sure(k.o.tt_min_rem)} ile ${b(k.z)} var.</p>`; return; }
    if (yon === 'B3') {
      e.innerHTML = bas + `<p>${a.o.zid_same_l1n1 ? `Bu kural önce şirketin planına bakar. Aynı gruptaki bölgeler içinde kodu şu anki bölgeye en yakın olan ${b(a.z)}. Eşitlik olursa daha yakın olanı seçer.`
        : `Şu anki bölgenin plan grubunda teslimat kalmadı. Kural bu durumda en yakın bölgeyi seçer: ${b(a.z)}, ${sure(a.o.tt_min_rem)}.`}</p>`; return;
    }
    const n = C.neden(v, model[yon], a.x, k.x), g = Object.entries(n.pay).sort((p, q) => q[1] - p[1]);
    const art = g.filter(q => q[1] > .1 * n.fark && q[1] > .02), eks = g.filter(q => q[1] < -.1 * n.fark && q[1] < -.02).reverse(), mx = Math.max(...g.map(q => Math.abs(q[1])), 1e-9);
    const ol = art.length ? olgu(art[0][0], a, k) : '', ol2 = art[1] ? olgu(art[1][0], a, k) : '';
    let m = art.length ? `En çok <b>${ETK[art[0][0]]}</b> etkili oldu${ol ? ': ' + ol : ''}.` : 'İki bölge model için neredeyse eşit.';
    if (ol2) m += ` Ayrıca ${ol2}.`;
    if (eks.length) m += ` Buna karşılık ${ETK[eks[0][0]]} ${ek(k.z, 2).replace(/<\/?b>/g, '')} yana.`;
    if (n.fark < .4) m += ' İkisi arasındaki fark küçük, model burada kararsız.';
    e.innerHTML = bas + `<p>${m}</p><div class="grafik"><span class="kucuk">Neler etkili oldu? ${i_('neden')}</span><div class="pay">` + g.map(([q, d]) => {
      const w = Math.abs(d) / mx * 50;
      return `<div><span>${PAY[q]} ${i_(q)}</span><i style="--w:${w.toFixed(1)}%;--l:${(d < 0 ? 50 - w : 50).toFixed(1)}%;--r:${d < 0 ? 'var(--soft)' : 'var(--vur)'}"></i></div>`;
    }).join('') + `</div><div class="uc"><span>${b(k.z)} lehine</span><span>${b(a.z)} lehine</span></div></div>`
      + `<p class="kucuk">Modelin ilk üç adayı: ${L.slice(0, 3).map(c => `${b(c.z)} (${puan(c.s)})`).join(', ')}. Puan 100 üzerinden. ${i_('puan')}</p>`;
  }
  const puan = s => { const p = C.sig(s) * 100; return p < 1 ? '1’den az' : p > 99 ? '99’dan çok' : Math.round(p); };

  /* ---------- Karne ---------- */
  function izleKarne(k) {
    const ust = acik ? adim : adim - 1, d = [];
    for (let i = 0; i <= ust; i++) {
      const L = tahmin(gecmisN(ADIM[i].son))[k];
      d.push(!L || !ADIM[i].puanli ? null : L[0].z === ADIM[i].hedef);
    }
    return d;
  }
  const karne = k => mod === 'izle' ? izleKarne(k) : kur.karne.map(q => q.t[k] === undefined ? null : q.t[k] === q.z);

  /* ---------- Çizim ---------- */
  const dugme = (id, ad, f, o = {}) => ({ id, ad, f, ...o });
  function dugmeler(l) {
    const odak = document.activeElement && document.activeElement.id;
    $('dug').innerHTML = l.map(d => `<button id="${d.id}" class="${d.ana ? 'ana' : ''}" ${d.kapali ? 'aria-disabled="true"' : ''} data-ne="${NE[mod][d.id]}" aria-description="${NE[mod][d.id]}">${d.ad}${SORU}</button>`).join('');
    l.forEach(d => { $(d.id).onclick = d.kapali ? null : d.f; });
    if (odak && $(odak) && l.some(d => d.id === odak)) $(odak).focus();
  }

  function ciz() {
    const izle = mod === 'izle', gecmis = simdiki(), s = gecmis.length > 1 ? tahmin(gecmis) : null;
    const bitti = !izle && s && !Object.values(s)[0].length;
    const A = izle ? ADIM[adim] : null, cur = gecmis.length > 1 ? v.bolge[gecmis[gecmis.length - 1]] : -1;
    const L = s && !bitti && s[yon], secim = L ? L[0].z : -1, gercek = izle && acik ? A.hedef : -1;
    $('m-izle').setAttribute('aria-pressed', izle); $('m-kur').setAttribute('aria-pressed', !izle);
    const K = izle ? null : kalanlar(gecmis), O = K && onerilen(K);
    document.querySelector('.yer').classList.toggle('kur', !izle); $('listek').hidden = izle || bitti;
    document.querySelector('.yontem').hidden = !izle && !kur.karne.length;
    haritaCiz(gecmis, izle ? secim : -1, gercek, O && new Map(O.map(q => [q.z, q])));
    if (O) listeCiz(O);

    /* Üst durum */
    if (izle) {
      $('soru').innerHTML = acik ? `Kurye ${ek(A.hedef, 1)} gitti.` : `Kurye ${ek(cur, 0)} bitirdi. Sırada neresi var?`;
      const g = new Set(gecmis);
      if (bilgiZ >= 0) {
        const kl = r.duraklar[bilgiZ].filter(i => !g.has(i)).length;
        $('not').innerHTML = `${b(bilgiZ)}: ${r.duraklar[bilgiZ].length} teslimat, ${kl ? kl + ' tanesi kaldı' : 'hepsi bitti'}. Şirketin kodu ${v.kod[bilgiZ]}.`;
      } else if (!A.puanli) $('not').textContent = 'Bu adımda bir durağın bölgesi verilerde kayıtlı değil. O yüzden kimseye puan yazılmıyor.';
      else if (acik) {
        const bil = YON.filter(y => s[y.k] && s[y.k][0].z === A.hedef).length, top = YON.filter(y => s[y.k]).length;
        $('not').textContent = bil === top ? 'Bütün yöntemler bildi.' : bil ? `${top} yöntemden ${bil} tanesi bildi.` : 'Hiçbir yöntem bilemedi.';
      } else $('not').textContent = `${YON.find(y => y.k === yon).ad} tahmini: ${s[yon] ? b(s[yon][0].z) : 'yükleniyor'}.`;
      const son = adim === ADIM.length - 1;
      dugmeler([
        dugme('geri', 'Geri', () => { dur(); acik ? acik = false : (adim--, acik = true); bilgiZ = -1; ciz(); }, { kapali: !adim && !acik }),
        acik ? son ? dugme('ileri', 'Gün bitti', () => {}, { ana: 1, kapali: 1 }) : dugme('ileri', 'Sonraki adım', () => { dur(); ilerle(); }, { ana: 1 })
          : dugme('ileri', 'Nereye gitti?', () => { dur(); ilerle(); }, { ana: 1 }),
        dugme('oynat', oyna ? 'Durdur' : 'Oynat', () => { oyna ? dur() : baslat(); ciz(); }, { kapali: son && acik }),
        dugme('sifir', 'Sıfırla', () => { dur(); adim = 0; acik = false; bilgiZ = -1; ciz(); }, { kapali: !adim && !acik }),
        dugme('devral', 'Buradan ben çizeyim', () => { dur(); kurBasla(gecmisN(ADIM[adim].son)); })]);
    } else {
      $('soru').innerHTML = cur < 0 ? 'Depodan çıkıyorsun. İlk nereye?' : bitti ? 'Rotan tamam.' : `${ek(cur, 0)} bitirdin. Sırada neresi var?`;
      $('not').innerHTML = cur < 0 ? 'Listeden ya da haritadan seç.' : bitti ? `XGBoost ${kur.karne.length} seçiminden ${karne('XGB').filter(Boolean).length} tanesini bildi.` : `Şimdiye kadar yaklaşık ${saat(toplamYol(kur.sira) - r.sure(kur.gecmis[kur.gecmis.length - 1], v.depo))} yol.`;
      dugmeler([dugme('geri', 'Geri al', () => { kur = kur.once; ciz(); }, { kapali: !kur.once }),
        dugme('sifir', 'Sıfırla', () => { const o = kur; kurBasla([v.depo]); kur.once = o; ciz(); }, { kapali: cur < 0 })]);
    }

    $('sayac').textContent = izle ? `Adım ${adim + 1} / ${ADIM.length}` : `${kur.sira.length} / ${r.K} bölge`;
    document.querySelector('.sb .bi').dataset.b = izle ? 'adim' : 'secimler';
    /* Adım şeridi: seçili yöntemin geçmişi */
    const d = karne(yon);
    $('serit').innerHTML = izle ? ADIM.map((_, i) => `<button class="${i < d.length ? d[i] === null ? '' : d[i] ? 'ok' : 'no' : ''} ${i === adim ? 'simdi' : ''}" data-i="${i}" aria-label="Adım ${i + 1}${i < d.length && d[i] !== null ? d[i] ? ', bildi' : ', bilemedi' : ''}">${i < d.length && d[i] !== null ? d[i] ? '✓' : '✗' : ''}</button>`).join('')
      : d.map((q, i) => `<button disabled class="${q ? 'ok' : 'no'}" style="opacity:1;max-width:34px" aria-label="Seçim ${i + 1}, ${q ? 'bildi' : 'bilemedi'}">${q === null ? '' : q ? '✓' : '✗'}</button>`).join('');

    /* Yöntemler */
    $('bas-t').textContent = izle ? 'Tahmini' : 'Beklediği'; $('bas-r').innerHTML = (izle ? 'Bu rotada bildiği ' : 'Seni bildiği ') + i_(izle ? 'rotada' : 'seni');
    const T = izle ? s : kur.son && kur.son.s, G = izle ? gercek : kur.son ? kur.son.z : -1;
    $('yon').innerHTML = YON.map(y => {
      const Q = T && T[y.k], h = karne(y.k).filter(q => q !== null), n = h.filter(Boolean).length;
      const t = !KURAL[y.k] && !model[y.k] ? `<small>${hata ? 'yüklenemedi' : 'yükleniyor'}</small>` : Q ? cip(Q[0].z) : '<small>bekliyor</small>';
      const im = Q && G >= 0 && (!izle || A.puanli) ? Q[0].z === G ? '<em class="ok-y" title="bildi">✓</em>' : '<em class="no-y" title="bilemedi">✗</em>' : '';
      return `<button id="y-${y.k}" aria-pressed="${y.k === yon}"><span class="ad"><b>${y.ad}</b><small>${y.ne}</small></span><span class="ta">${t}${im}</span><span class="sa">${h.length ? `${n} / ${h.length}` : '–'}</span><span class="sa">%${say(v.genel[y.k].oran * 100)}</span></button>`;
    }).join('');
    if (izle) nedenCiz(s); else if (bitti) kurSonu(); else karsilastir();
  }
  $('yon').addEventListener('click', e => { const q = e.target.closest('button'); if (q) { yon = q.id.slice(2); ciz(); $(q.id).focus(); } });
  $('serit').addEventListener('click', e => { const q = e.target.closest('button[data-i]'); if (q) { dur(); adim = +q.dataset.i; acik = false; bilgiZ = -1; ciz(); } });

  /* Düğme ipucu */
  const ip = $('ipucu');
  let ipD = null, ipZ = 0, dokunus = false;
  function ipKapat() { clearTimeout(ipZ); ip.hidden = true; ipD = null; }
  function ipAc(q) {
    if (!q.isConnected) return;
    ip.textContent = q.dataset.ne; ip.hidden = false;
    const R = q.getBoundingClientRect(), w = ip.offsetWidth, h = ip.offsetHeight, G = document.documentElement.clientWidth;
    ip.style.left = Math.max(10, Math.min(G - w - 10, R.left + R.width / 2 - w / 2)) + 'px';
    ip.style.top = (R.bottom + h + 14 > innerHeight ? R.top - h - 8 : R.bottom + 8) + 'px';
  }
  document.addEventListener('pointerover', e => {
    if (e.pointerType === 'touch') return;
    const q = e.target.closest('[data-ne]');
    if (!q) return ipKapat();
    const hemen = e.target.closest('.sr');
    if (q === ipD && !(hemen && ip.hidden)) return;
    ipKapat(); ipD = q; ipZ = setTimeout(() => ipAc(q), hemen ? 60 : 450);
  });
  document.addEventListener('pointerdown', e => { dokunus = e.pointerType === 'touch'; ipKapat(); }, true);
  document.addEventListener('click', e => {          // telefonda ? yalnız açıklar, düğmeyi çalıştırmaz
    const m = dokunus && e.target.closest('.sr');
    if (m) { e.preventDefault(); e.stopPropagation(); ipAc(m.closest('[data-ne]')); }
  }, true);
  document.addEventListener('focusin', e => { const q = e.target.closest('[data-ne]'); if (q && q.matches(':focus-visible') && !dokunus) ipAc(q); });
  document.addEventListener('focusout', ipKapat);
  addEventListener('scroll', ipKapat, { passive: true });
  for (const [k, t] of [['m-izle', 'Gerçek kuryenin rotasını adım adım izlersin.'], ['m-kur', 'Bölgeleri sen seçersin, yöntemler seni tahmin etmeye çalışır.'], ['d-ac', 'Sayfanın altındaki teknik notları açar.']]) {
    $(k).dataset.ne = t; $(k).setAttribute('aria-description', t); $(k).insertAdjacentHTML('beforeend', SORU);
  }

  const kut2 = $('bilgi');
  let acan = null;
  function bilKapat(odak) { if (!acan) return; kut2.hidden = true; if (odak && acan.isConnected) acan.focus(); acan = null; }
  document.addEventListener('click', e => {
    const q = e.target.closest('.bi');
    if (!q) { if (!e.target.closest('#bilgi') || e.target.id === 'b-kap') bilKapat(e.target.id === 'b-kap'); return; }
    if (q === acan) return bilKapat();
    dur(); if ($('oynat')) $('oynat').firstChild.data = 'Oynat';
    acan = q; const [t, d] = BIL[q.dataset.b]; $('b-t').textContent = t; $('b-d').innerHTML = d; kut2.hidden = false;
    const R = q.getBoundingClientRect(), w = kut2.offsetWidth, h = kut2.offsetHeight, G = document.documentElement.clientWidth;
    kut2.style.left = Math.max(10, Math.min(G - w - 10, R.left + R.width / 2 - w / 2)) + 'px';
    kut2.style.top = Math.max(10, Math.min(innerHeight - h - 10, R.bottom + h + 14 > innerHeight && R.top > h + 14 ? R.top - h - 8 : R.bottom + 8)) + 'px';
  });
  addEventListener('keydown', e => { if (e.key === 'Escape') { bilKapat(true); ipKapat(); } });
  addEventListener('scroll', () => bilKapat(), { passive: true });
  document.querySelectorAll('[data-i-yer]').forEach(e => { e.innerHTML = i_(e.dataset.iYer); });

  /* ---------- Oynatma ---------- */
  function ilerle() { bilgiZ = -1; if (!acik) acik = true; else if (adim < ADIM.length - 1) { adim++; acik = false; } ciz(); }
  function dur() { clearInterval(oyna); oyna = 0; }
  function baslat() { oyna = setInterval(() => { if (acik && adim === ADIM.length - 1) dur(); else ilerle(); if (acik && adim === ADIM.length - 1) { dur(); ciz(); } }, 1700); }

  /* ---------- Sırayı kurma ---------- */
  const kisa = s => s < 60 ? Math.round(s) + ' sn' : say(s / 60) + ' dk';
  const planda = o => !o.zid_same_l1n1 ? 'başka grup' : o.zid_d_n2 + o.zid_d_l2 <= 1 ? 'komşu' : 'uzak';
  /* Teslimatı kalan bölgeler, bulunulan duraktan araç süresine göre. İlk seçimde depodan. */
  function kalanlar(gecmis) {
    const g = new Set(gecmis), son = gecmis[gecmis.length - 1], cur = v.bolge[son];
    const o = cur >= 0 ? new Map(tahmin(gecmis).B2.map(c => [c.z, c.o])) : null;
    return r.duraklar.map((d, z) => ({ z, k: d.filter(i => !g.has(i)) })).filter(q => q.k.length && q.z !== cur)
      .map(q => ({ z: q.z, n: q.k.length, sn: Math.min(...q.k.map(i => r.sure(son, i))), plan: o ? planda(o.get(q.z)) : '' }))
      .sort((p, q) => p.sn - q.sn);
  }
  /* En yakın dört bölge ve plandaki komşular */
  const onerilen = l => l.filter((q, i) => i < 4 || q.plan === 'komşu').slice(0, 7);
  /* Depodan çıkıp dönene kadar tahmini yol. İki rota da aynı kuralla gezilir: bölge içinde hep en yakın durak. */
  function toplamYol(sira) {
    let g = [v.depo]; for (const z of sira) g = C.bolgeyiGez(r, g, z);
    return g.reduce((t, i, k) => t + r.sure(i, k + 1 < g.length ? g[k + 1] : v.depo), 0);
  }
  const saat = s => { const d = Math.round(s / 60); return d < 60 ? d + ' dk' : `${Math.floor(d / 60)} sa ${d % 60} dk`; };

  function kurBasla(gecmis) {
    mod = 'kur'; bilgiZ = -1;
    kur = { gecmis, sira: [...new Set(gecmis.map(i => v.bolge[i]).filter(z => z >= 0))], karne: [], son: null, once: null }; ciz();
  }
  function sec(z) {
    const g = kur.gecmis, cur = g.length > 1 ? v.bolge[g[g.length - 1]] : -1;
    if (z === cur || r.duraklar[z].every(i => g.includes(i))) return;
    const s = g.length > 1 ? tahmin(g) : null, t = {};
    if (s) for (const k in s) t[k] = s[k][0].z;
    kur = { gecmis: C.bolgeyiGez(r, g, z), sira: kur.sira.concat(z), once: kur, karne: s ? kur.karne.concat({ z, t }) : kur.karne, son: s ? { z, s, cur } : null };
    ciz();
  }

  function listeCiz(l) {
    $('liste').innerHTML = `<div class="tb"><span>Buraya yakın yerler</span><span>Yol</span><span>Teslimat</span><span>Planda ${i_('komsu')}</span></div>`
      + l.map(q => `<button data-z="${q.z}"><b>${b(q.z)}</b><span>${kisa(q.sn)}</span><span>${q.n}</span><span class="${q.plan === 'komşu' ? 'kom' : 'soft'}">${q.plan || '–'}</span></button>`).join('');
  }
  $('liste').addEventListener('click', e => { const q = e.target.closest('button[data-z]'); if (q) sec(+q.dataset.z); });

  /* Son seçim ile yöntemin beklediği yan yana */
  function karsilastir() {
    const S = kur.son, y = YON.find(q => q.k === yon), L = S && S.s[yon], e = $('neden');
    if (!S) { e.innerHTML = '<h2>Seçimin ve tahminler</h2><p class="not">Sen seçene kadar tahminler gizli. Seçince, yöntemlerin senden ne beklediği burada çıkar.</p>'; return; }
    if (!L) { e.innerHTML = `<h2>${y.ad}</h2><p class="not">${hata || 'Model yükleniyor.'}</p>`; return; }
    const a = L[0], ben = L.find(q => q.z === S.z), n = L.indexOf(ben) + 1, ayni = a.z === S.z;
    const yk = c => 1 + L.filter(q => q.o.tt_min_rem < c.o.tt_min_rem).length;
    const sut = c => [`${kisa(c.o.tt_min_rem)}<small>${yk(c) === 1 ? 'en yakını' : `yakınlıkta ${yk(c)}. sırada`}</small>`, planda(c.o), c.o.cand_n_remaining];
    const p = sut(ben), q = sut(a);
    let m;
    if (L.length === 1) m = 'Zaten tek bölge kalmıştı.';
    else if (ayni) m = 'Sen de yöntem de aynı yeri seçtiniz.';
    else if (yon === 'B2') m = 'Bu kural hep en yakını bekler.';
    else if (yon === 'B3') m = 'Bu kural önce şirketin planındaki en yakın koda bakar.';
    else {
      const f = Object.entries(C.neden(v, model[yon], a.x, ben.x).pay).sort((x, w) => w[1] - x[1])[0];
      m = `Senin seçtiğin yer, modelin listesinde ${n}. sıradaydı. Farkı en çok <b>${ETK[f[0]]}</b> yarattı.`;
      if (yk(ben) > 3 && planda(ben.o) !== 'komşu') m += ' Model gerçek kuryelerden öğrendi. Onlar çoğunlukla yakındaki ya da planda komşu olan bölgeye gidiyor, bu yüzden uzak seçimleri bilemiyor.';
    }
    e.innerHTML = `<h2>${ayni ? `${y.ad} da bunu bekliyordu` : `${y.ad} başka yer bekliyordu`} ${i_(yon)}</h2>
      <div class="kars"><span></span><b>Sen<br>${b(S.z)}</b><b class="${ayni ? '' : 'vur'}">Beklenen<br>${b(a.z)}</b>
      ${['Yol', 'Planda', 'Teslimat'].map((t, i) => `<span class="soft">${t}</span><span>${p[i]}</span><span>${q[i]}</span>`).join('')}</div><p>${m}</p>`;
  }
  function kurSonu() {
    const x = toplamYol(kur.sira), k = toplamYol(KURYE), mx = Math.max(x, k), d = Math.round(Math.abs(x - k) / 60);
    $('neden').innerHTML = `<h2>Senin rotan ve kuryeninki ${i_('toplam')}</h2><div class="top">
      <span>Senin sıran<b>${saat(x)}</b></span><i style="--w:${x / mx * 100}%;--r:var(--vur)"></i>
      <span>Kuryenin sırası<b>${saat(k)}</b></span><i style="--w:${k / mx * 100}%;--r:var(--soft)"></i></div>
      <p>${d < 1 ? 'İki sıranın yolu neredeyse aynı.' : `Senin sıranda yol ${d} dakika daha ${x > k ? 'uzun' : 'kısa'}.`} Bu yalnız tahmini yol süresi. Trafik, teslim saatleri ve park yeri hesapta yok, o yüzden hangi rotanın daha iyi olduğunu göstermez.</p>`;
  }
  $('m-izle').onclick = () => { mod = 'izle'; ciz(); };
  $('m-kur').onclick = () => { dur(); if (kur) { mod = 'kur'; ciz(); } else kurBasla([v.depo]); };

  /* ---------- Sabit metinler ---------- */
  const AY = 'Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık'.split(' ');
  const gun = t => { const [y, a, g] = t.split('-'); return `${+g} ${AY[a - 1]} ${y}`; };
  const bin = x => x.toLocaleString('tr-TR'), g = v.genel;
  const detayCiz = () => { $('detay').innerHTML = [
    ['Testte bildiği', `Kuryenin sıradaki bölgesini ilk tahminde bilme oranı. Modellerin görmediği ${bin(v.genel_n[1])} rota ve ${bin(v.genel_n[0])} seçim üzerinden ölçüldü. XGBoost, en yakın bölge kuralından ${say((g.XGB.oran - g.B2.oran) * 100)} puan, komşu kod kuralından ${say((g.XGB.oran - g.B3.oran) * 100)} puan önde.`],
    ['Bölge numaraları', 'Numaralar yalnız ad, rastgele verildi ve sırayı göstermez. Şirketin asıl kodu “Kuryenin günü” görünümünde bölgeye dokununca çıkar.'],
    ['Şirket planı', 'Bölge kodları Amazon’un kendi planından gelir. Örneğin B-12.3C ile B-12.2C aynı gruptadır ve kodları birbirine yakındır. Planın nasıl hazırlandığı veri setinde açıklanmıyor.'],
    ['Neden bölümü', 'Modelin ilk iki adayının puan farkı dört etken grubuna bölünür (grup Shapley değeri). Payların toplamı farkın tamamına eşittir. Bu, modelin neye baktığını anlatır; kuryenin aklından geçeni anlatmaz.'],
    ['Puan', 'Modelin bir bölgeye verdiği 0 ile 100 arası değer. Modeller farklı ölçek kullandığı için puanlar yalnız aynı modelin içinde karşılaştırılır.'],
    ['Süreler', 'Veri setindeki tahmini araç süreleridir, ölçülmüş gerçek süre değildir.'],
    ['Sırayı sen kur', 'Turuncu çerçeveli bölgeler en yakın dört bölge ve plandaki komşulardır, başka bölge de seçilebilir. Tahminler seçimden önce gösterilmez. Seçilen bölgenin içindeki duraklar, son duraktan başlanıp hep en yakın kalan durağa gidilerek sıralanır. Tahminler her seçimden sonra tezdeki modellerle yeniden hesaplanır.'],
    ['Bu rota', `Modeller bu rotayı eğitimde görmedi. ${ADIM.length} geçişin ${ADIM.filter(a => a.puanli).length} tanesi puanlanıyor. Kalanlarda bir durağın bölgesi kayıtlı değil. İlk bölge tahmin edilmiyor.`],
    ['Veri', 'Merchán ve diğerleri (2024), 2021 Amazon Last Mile Routing Research Challenge: Data Set. Lisans: <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>. Veri bu demo için işlendi, ticari amaçla kullanılamaz.'],
  ].map(([t, d]) => `<div><dt>${t}</dt><dd>${d}</dd></div>`).join(''); };

  $('d-ac').onclick = () => { $('dt').open = true; $('dt').scrollIntoView({ behavior: 'smooth' }); };

  /* ---------- Rota seçimi: her rotada kalınan yer saklanır ---------- */
  function rotaAc(i) {
    dur(); bilKapat();
    if (ri >= 0) Object.assign(durumlar[ri], { adim, acik, kur });
    ri = i; v = ROTALAR[i]; r = C.rotaKur(v); ADIM = C.gercekAdimlar(r);
    KURYE = [...new Set([ADIM[0].z, ...ADIM.map(a => a.hedef)])];
    ({ adim, acik, kur, bellek } = durumlar[i]); bilgiZ = -1;
    $('giris').textContent = `Gerçek bir Amazon rotası. ${r.K} bölge, ${v.bolge.length - 1} teslimat.`;
    haritaKur(); detayCiz();
    if (mod === 'kur' && !kur) kurBasla([v.depo]); else ciz();
  }
  $('rota').innerHTML = ROTALAR.map((q, i) => `<option value="${i}">${q.sehir}, ${gun(q.tarih)}</option>`).join('');
  $('rota').onchange = e => rotaAc(+e.target.value);
  rotaAc(0);

  /* Büyük modeller ekran açıldıktan sonra gelir */
  const yukle = s => new Promise((ok, no) => { const e = document.createElement('script'); e.src = s; e.onload = ok; e.onerror = () => no(Error(s)); document.body.append(e); });
  (async () => {
    try {
      await yukle('veri/xgb.js'); const x = await C.paketAc(self.XGB_PAKET); self.XGB_PAKET = null;
      model = C.modeller(v, null, x); ciz();
      await yukle('veri/rf.js'); const f = await C.paketAc(self.RF_PAKET); self.RF_PAKET = null;
      model = C.modeller(v, f, x); ciz();
    } catch (e) { console.error(e); hata = 'Model yüklenemedi. Sayfayı yenile ya da veri klasörünün yanında durduğunu kontrol et.'; ciz(); }
  })();
})();
