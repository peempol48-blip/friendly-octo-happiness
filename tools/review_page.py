"""Offline summary of the actual checks, with no external scripts or fonts."""

from html import escape

import pandas as pd


def render(s, compare, annual):
    tr, va = (s["periods"][k] for k in ("train", "validation"))
    gate = s["gates"]
    names = {"mom": "Momentum", "lv": "Low Volatility"}
    models = {"season": "ไตรมาส", "regime": "ภาวะตลาด", "estimate": "ไตรมาส + ภาวะตลาด"}
    rows = []
    for row in compare[compare.role == "retrospective"].itertuples():
        delta = row.mae - row.baseline_mae
        values = ("<td colspan=3>ข้อมูลไม่พอ</td>" if pd.isna(delta) else
                  f'<td>{row.baseline_mae:.4f}</td><td>{row.mae:.4f}</td>'
                  f'<td class="{"ok" if delta < 0 else "warn"}">{delta:+.4f}</td>')
        rows.append(f"<tr><td>{names[row.factor]}</td><td>{models[row.model]}</td>"
                    f"<td>{row.matched}/{row.total}</td>{values}</tr>")
    years = []
    for year, g in annual.groupby("year"):
        data = g.set_index("factor")
        a, b = data.loc["mom"], data.loc["lv"]
        years.append(f'<tr><td>{year}</td><td>{a.train_months // 12}</td><td>{a.down}/12</td>'
                     f'<td>{a.stress}/12</td><td>{a.scored}/12</td><td>{a.mean_ic:+.3f}</td>'
                     f'<td>{b.mean_ic:+.3f}</td></tr>')
    status = "ยังยืนยันไม่ได้" if s["research_blocked"] else "ตรวจเกณฑ์รายข้อ"
    volume = s["volume"]
    examples = ", ".join(f"{escape(i)} ({escape(d)})" for d, i in volume["events"][:4])
    nav = ("มูลค่าพอร์ตและเงินสดตรงกันทุกวัน" if max(s["max_nav_delta"], s["max_cash_delta"]) == 0
           else f'ผลต่างสูงสุดของมูลค่าพอร์ต {s["max_nav_delta"]:.8g} และเงินสด {s["max_cash_delta"]:.8g}')
    tests = " · ".join(f'{escape(k)} {"ผ่าน" if v else "ไม่ผ่าน"}' for k, v in {
        "G1 Momentum": gate["G1"]["mom"], "G1 Low Volatility": gate["G1"]["lv"],
        "G3a": gate["G3a"], **{f"G3b {m}": x for m, x in gate["G3b"].items()}}.items())
    qrows = "".join(f'<tr><td>Q{x["bucket"]}</td><td>{x["down"]}/{x["months"]}</td>'
                    f'<td>{y["down"]}/{y["months"]}</td><td>'
                    f'{"มีทั้งสองภาวะ" if x["both_trends_observed"] and y["both_trends_observed"] else "เทียบสองภาวะไม่ได้"}</td></tr>'
                    for x, y in zip(tr["quarter"], va["quarter"], strict=True))
    ai = s["ai"]
    wf = ai["e6"]
    wf_note = "ยังไม่มีผลที่ยืนยันได้"
    if wf["state"] == "checked":
        wf_note = (f'{"ผ่าน" if wf["passed"] else "ไม่ผ่าน"} 13 ปี · ผลต่างเฉลี่ยเทียบ 50/50 '
                   f'{wf["mean"]*100:+.4f} จุดเปอร์เซ็นต์ต่อเดือน · p = {wf["p"]:.4f}')
    return f"""<!doctype html><html lang="th"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Factor Lab · ผลตรวจความพร้อม</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f7;color:#142e40;font:16px/1.6 'Leelawadee UI',Tahoma,sans-serif}}
main{{max-width:1120px;margin:auto;padding:22px}}header,section,article{{border-radius:16px;padding:20px 24px}}
header{{background:#102e40;color:white}}h1,h2,p{{margin:6px 0 12px}}h1{{font-size:30px}}h2{{font-size:22px}}
header small{{color:#95eee0}}small{{color:#536775}}section,article{{background:white;border:1px solid #d9e2e7}}
section,.cards{{margin:16px 0}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
strong{{display:block;font-size:21px}}.ok,a{{color:#006958}}.warn{{color:#a34317}}
table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:8px 12px;border-bottom:1px solid #dde6e9;text-align:right}}td:first-child,th:first-child{{text-align:left}}
th{{background:#e9f1f5}}.scroll{{overflow:auto;margin:12px 0}}a{{display:inline-block;margin:4px 14px 4px 0}}
summary{{cursor:pointer;font-weight:bold}}.bar{{border-radius:4px;overflow:hidden;height:12px;background:#e4eaee;margin:6px 0 15px}}
.bar i{{display:block;height:100%;background:#147d77}}@media(max-width:730px){{main{{padding:10px}}.cards{{grid-template-columns:1fr}}section,article{{padding:15px}}}}
</style><main><header><small>FACTOR LAB　/　{escape(s["time"])}</small>
<h1>ผลตรวจความพร้อมของระบบวิจัย</h1>ตรวจผลฐานที่บันทึกไว้และทดลองแบ่งปีใหม่ โดยไม่เพิ่มประวัติการทดลอง</header>
<div class="cards"><article>โปรแกรม<strong class="ok">เปิดดูได้</strong>หน้าจอแสดง {s["app"]["tabs"]} แท็บและ {s["app"]["tables"]} ตาราง</article>
<article>ข้อมูลและผลฐาน<strong class="ok">ตรงกันทั้งสองช่วง</strong>ตรวจไฟล์ {sum(r["outputs"] for r in s["runs"].values())} รายการ รวมถึงเดือนถือครอง</article>
<article>หลักฐานของกลยุทธ์<strong class="warn">{status}</strong>ดูจำนวนตัวอย่างและเกณฑ์ด้านล่าง</article></div>
<section><h2>AI ตรวจความพร้อม</h2>
<p>k-NN ในเครื่องแจ้งเตือน {ai["flagged"]} จาก {ai["scored"]} เดือนที่ตรวจได้
ความผิดปกติเป็นสัญญาณให้ตรวจซ้ำ ข้อมูลที่ขาดเป็นประจำอาจไม่ถูกแจ้งเตือน</p>
<p>หุ้นออกจากดัชนีที่มีราคา {ai["priced"]}/{ai["exits"]} · สิ่งที่ยังไม่ผ่าน {", ".join(ai["blockers"]) or "ไม่มี"}</p>
<p>E6 เลือกวิธีจาก Sharpe ของปีที่ผ่านมา · {wf_note} ผลนี้ไม่รวมต้นทุนสลับวิธีข้ามปีเพิ่มเติม</p>
<a href="ai_months.csv">ข้อมูลตรวจรายเดือน</a> เปิดเมนู AI ในแอปเพื่อดูเกณฑ์และสิ่งที่ต้องตรวจต่อ</section>
<section><h2>ข้อมูลเพียงพอแค่ไหน</h2>
Train · มีราคาเฉลี่ย {tr["mean_priced_share"]:.2%} ของสมาชิก เทียบกับขั้นต่ำ G5 ที่ {s["coverage_min"]:.0%}
<div class="bar"><i style="width:{tr["mean_priced_share"]:.3%}"></i></div>
Validation · มีราคาเฉลี่ย {va["mean_priced_share"]:.2%} ของสมาชิก
<div class="bar"><i style="width:{va["mean_priced_share"]:.3%}"></i></div>
<p>สัดส่วนมีราคาเป็นเพดานของสูตรใหม่ G5 วัดเฉพาะ Train และอาจต่ำกว่านี้หากสูตรคำนวณไม่ได้
ช่วง Validation มีขาลง {va["trends"]["down"]["months"]} เดือน เกณฑ์ G3a ต้องการอย่างน้อย {s["min_months"]} เดือนต่อทิศทาง</p>
<div class="scroll"><table><tr><th>ช่วงถือหุ้น</th><th>ขาลงใน Train</th><th>ขาลงใน Validation</th><th>จำนวนตัวอย่าง</th></tr>{qrows}</table></div>
<small>{tests}</small></section>
<section><h2>Walk-Forward พอร์ตจำลอง · {s["annual_folds"]} รอบ</h2>
<p>เริ่มจากข้อมูล 5 ปีเต็มแล้วเพิ่มปีละครั้ง จำลอง Train และ Test แยกบัญชีทุกครั้ง คงทั้ง 4 วิธีไว้ทุกปี
หักต้นทุน {s["cost_bps"]} bps ใช้ราคาล่าสุดเมื่อราคาหาย ไม่สั่งขายจากข้อมูลการสิ้นสุดที่รู้ภายหลัง
ผลใช้สำรวจย้อนหลัง แยกจากเกณฑ์ E6 และไม่ใช้คัดเลือกวิธีลงทุน</p>
<a href="portfolio_folds.csv">ผลพอร์ตรายปี</a><a href="portfolio_months.csv">ผลพอร์ตรายเดือน</a>
<p>เปิดแอปแล้วเลือก Walk-Forward ในแถบซ้ายเพื่อเทียบช่วงฝึกกับปีทดสอบ</p></section>
<section><h2>การแยกตามฤดูกาลช่วยทำนายความแม่นของสูตรหรือไม่</h2>
<p>ใช้ประวัติอย่างน้อย 5 ปีเต็ม ประมาณค่า Rank IC ในปีถัดไป แล้วขยายช่วงอดีตครั้งละปี
IC วัดว่าอันดับหุ้นสอดคล้องกับอันดับผลตอบแทนแค่ไหน ค่าคลาดเคลื่อนเฉลี่ยยิ่งต่ำยิ่งดี
ผลต่างบวกแปลว่าแบ่งกลุ่มแล้วคลาดเคลื่อนมากขึ้น</p>
<div class="scroll"><table><tr><th>สูตร</th><th>แบ่งด้วย</th><th>เดือนที่เทียบได้</th><th>ไม่แบ่ง</th>
<th>แบ่งกลุ่ม</th><th>ผลต่าง</th></tr>{"".join(rows)}</table></div>
<small>เปรียบเทียบย้อนหลังในช่วง Validation เฉพาะเดือนชุดเดียวกันในแต่ละแถว
กลุ่มที่มีประวัติน้อยกว่า 3 เดือนเว้นไว้ เกณฑ์นี้ใช้แสดงผลสำรวจเท่านั้น ข้อมูลน้อยอาจผันผวนสูง</small></section>
<section><h2>ผล Rank IC รายปีทั้งหมด {s["annual_folds"]} รอบ</h2><div class="scroll"><table>
<tr><th>ปีทดสอบ</th><th>ปีฝึก</th><th>ขาลง</th><th>ผันผวนสูง</th><th>เทียบทั้งคู่ได้</th><th>IC โมเมนตัม</th><th>IC ผันผวนต่ำ</th></tr>
{"".join(years)}</table></div><p>ปี 2007–2010 ใช้ตรวจภายใน Train ส่วนปี 2011–2018 เคยเห็นผลมาแล้ว
ทุกปีมี 12 เดือน ผลนี้ใช้สำรวจและไม่ใช้เลือกน้ำหนักพอร์ต</p>
<details><summary>วิธีคำนวณและข้อจำกัด</summary>ตรึงค่าเฉลี่ยจากปีก่อนหน้า ณ สิ้นเดือนธันวาคม
ใช้ภาวะที่รู้ก่อนเริ่มถือในแต่ละเดือน ขึ้นหรือลงและสงบหรือผันผวนสูงรวม 4 ภาวะ
คำนวณผลจากราคาเปิดวันแรกถึงราคาปิดวันสุดท้ายในเดือน จึงรู้ผลได้ทันสิ้นปี
กฎนี้ต่างจาก IC เดิมที่มักวัดถึงราคาเปิดเดือนถัดไป ข้ามหุ้นที่ราคาไม่ครบและรายงานจำนวนไว้ในไฟล์รายเดือน
ข้อมูลหุ้นที่ออกจากดัชนียังไม่ครบ จึงอาจเกิดความเอนเอียง</details></section>
<section><h2>ถ้าขายช้าแล้วซื้อซ้ำเมื่อมีเงิน ผลจะเปลี่ยนไหม</h2>
<p>{nav} ตรวจ {s["days_checked"]:,} คู่วันและวิธี จาก 4 วิธีที่ต้นทุนฐาน โดยใช้เป้าหมายน้ำหนักเดิม
เทียบการซื้อส่วนที่ขาดเมื่อขายได้ และกรณีที่ไม่สมมติการขายย้อนหลังเมื่อราคาหาย
ผลเหมือนกันในรอบนี้ไม่ได้รับรองกรณีราคาขาดทุกแบบ การถือราคารอบสุดท้ายยังไม่ใช่หลักฐานว่าขายได้จริง</p>
<p>ตรวจหลังปิดตลาด พบการซื้อขายจำลองในวันที่ปริมาณซื้อขายเป็นศูนย์ {volume["zero_fills"]} รายการ
และปริมาณหาย {volume["missing"]} รายการ {examples} ควรตรวจที่มาของราคาก่อนสรุปว่าซื้อขายได้จริง</p>
<p>ตัวตรวจใช้เฉพาะผลฐาน การอนุมัติโดยมนุษย์และผล Holdout อยู่นอกขอบเขต</p>
<small>{escape(" / ".join(r["run_id"] for r in s["runs"].values()))}</small><br>
<a href="annual.csv">ผลรายปี</a><a href="comparison.csv">ความคลาดเคลื่อน</a><a href="walk_forward.csv">การประเมินทีละเดือน</a>
<a href="monthly.csv">IC และข้อมูลขาด</a><a href="execution.csv">เทียบการซื้อขาย</a><a href="status.json">สถานะระบบ</a></section></main></html>"""
