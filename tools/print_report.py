"""Print the standalone report using an existing browser and the system's CJK fonts."""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def preview(tab, path):
    """Render an English preview from the same scene tokens and frozen voxels."""
    tab.evaluate("""async () => {
        const div = document.createElement("div");
        div.id="paper-figure";
        div.style.cssText="width:1320px;padding:20px 24px;background:white;position:relative";
        const selected=[0,4,6];
        const views=[["photo","Front camera"],["s1","Stage 1"],["s2","Stage 2"]];
        const heading=selected.map(i=>{
            const s=R.scenes[i],f=s.frames[4];
            return '<strong>'+s.scene+'　/　'+f.radar.length+' radar points</strong>';
        }).join('');
        div.innerHTML='<div style="display:grid;grid-template-columns:120px repeat(3,1fr);align-items:center;gap:8px;font-size:18px;text-align:center">'+
            '<span></span>'+heading+
            views.map(([mode,label])=>'<b style="text-align:left">'+label+'</b>'+
                selected.map(i=>still(i,4,mode)).join('')).join('')+'</div>'+
            '<div style="margin:15px 0 0 128px;display:flex;gap:14px;align-items:center;font-size:17px">'+
            'Voxel height　−2.8 m <i class="ramp" style="width:180px;background:linear-gradient(90deg,'+
            palettes.height.join(',')+')"></i> +2.8 m <span style="margin-left:auto">nuScenes validation　/　Frame 21　/　Full predictions</span></div>';
        document.body.prepend(div);
        for (const canvas of div.querySelectorAll('canvas'))paintStill(canvas);
        await Promise.all(Array.from(div.querySelectorAll('img'),im=>im.decode()));
        await document.fonts.ready;
    }""")
    tab.locator("#paper-figure").screenshot(path=path)
    tab.locator("#paper-figure").evaluate("el => el.remove()")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path, default=Path("output/4D-ROLLS-nuScenes.html"))
    parser.add_argument("--out", type=Path, default=Path("output/pdf/4D-ROLLS-nuScenes.pdf"))
    parser.add_argument("--channel", default="msedge", help="Installed Playwright browser channel")
    parser.add_argument("--check", action="store_true", help="Exercise the offline viewer and capture previews")
    a = parser.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    url = a.html.resolve().as_uri()
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=a.channel, headless=True,
                                    args=["--disable-background-networking","--disable-gpu"])
        tab = browser.new_page(viewport=dict(width=1410,height=1100),offline=True)
        tab.on("pageerror", lambda e:errors.append(str(e)))
        tab.set_default_timeout(15000)
        tab.goto(url, wait_until="load",timeout=60000)
        if errors:
            raise RuntimeError(errors)
        preview(tab, a.html.with_name("voxel-comparison.png"))
        if a.check:
            temp = Path("tmp/pdfs")
            temp.mkdir(exist_ok=True,parents=True)
            tab.screenshot(path=temp/"desktop.png")
            before = tab.locator("#meta-s2").text_content()
            tab.locator("#next").click()
            assert before != tab.locator("#meta-s2").text_content()
            tab.locator("#scene").select_option("6")
            tab.locator('[data-cam="side"]').click()
            tab.locator('[data-scope="observed"]').click()
            tab.locator('[data-mode="semantics"]').click()
            tab.locator('[aria-label="放大联合模型 · 语义"]').click()
            assert tab.locator("#zoom").is_visible()
            tab.locator("#close").click()
            tab.locator("#play").click()
            tab.wait_for_timeout(750)
            tab.locator("#play").click()
            assert tab.locator("#scrub").input_value() != "4"
            tab.locator('[data-cam="top"]').click()
            tab.screenshot(path=temp/"interaction.png")
            res = tab.evaluate("""() => {
              let n=0;
              for(const c of R.scenes)for(const f of c.frames){
                if(grid(f).length!==245760)throw Error("Bad dimensions");
                const cm=Array.from({length:3},()=>[0,0,0,0]);let known=0;
                for(const b of grid(f)){
                  if((b&7)!==7)known++;
                  for(let k=0;k<3;k++){
                    const occupied=b&[8,16,96][k];
                    if((b&7)===7){if(occupied)cm[k][3]++;continue}
                    if(occupied)cm[k][(b&7)?0:1]++;
                    else if(b&7)cm[k][2]++
                  }
                }
                f.stats.forEach((s,k)=>{
                  if(cm[k].join()!==[s.tp,s.fp,s.fn,s.unknown].join()||known!==s.known)
                    throw Error("Bad counts for "+f.id);
                });
                n++
              }
              return n
            }""")
            assert res==72
            print("Offline replayed grids",res,flush=True)
            for width in [390,320,768,1024]:
                tab.set_viewport_size({"width":width,"height":950})
                report_width=tab.evaluate("document.documentElement.scrollWidth")
                print("Screen",width,report_width,flush=True)
                if width==390:
                    tab.evaluate("window.scrollTo({top:0,behavior:'instant'})")
                    tab.screenshot(path=temp/"mobile.png")
                if report_width>width+1:
                    errors.append("Screen overflow at "+str(width))
            tab.set_viewport_size(dict(width=1410,height=1100))
        tab.emulate_media(media="print")
        tab.goto(url+"?document=1#print", wait_until="load",timeout=120000)
        if errors:
            print("Issues",errors,flush=True)
        spacing = tab.evaluate("printReady()")
        print("Space before footer",spacing,flush=True)
        overflow=tab.evaluate("""Array.from(document.querySelectorAll('.sheet table,.sheet .scroll,.plate'))
          .filter(el=>el.scrollWidth-el.clientWidth>1).map(el=>[el.closest('.sheet').id,el.scrollWidth-el.clientWidth])""")
        if overflow:
            errors.append(f"Print overflow {overflow}")
        if len(spacing)!=15 or min(gap for _,gap in spacing)<3:
            errors.append("Unexpected page count or overlapping content")
        tab.pdf(path=a.out,prefer_css_page_size=True,print_background=True,display_header_footer=False,
                format="A4",margin=dict(top="0",bottom="0",left="0",right="0"))
        browser.close()
    print(a.out,a.out.stat().st_size,flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
