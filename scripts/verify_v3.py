"""Check the rendered v3 manuscripts against the compile log and expected passages."""
from pathlib import Path
import re
import sys
import pymupdf as pdf

root=Path(__file__).resolve().parents[2]
for language,name in [('en','thesis'),('id','IND_Skripsi')]:
    output=root/'.work'/('latex-'+language)
    document=pdf.open(output/(name+'.pdf'))
    log=(output/(name+'.log')).read_text(encoding='utf8',errors='replace')
    warnings=[line for line in log.splitlines() if re.search(r'undefined|Overfull|Warning:|multiply defined|^!',line,re.I)]
    print(language,len(document),warnings[:6])
    pages=[' '.join(p.get_text().split()) for p in document]
    broken=[(p.number+1,l.get('page')) for p in document for l in p.get_links() if l['kind']==1 and not 0<=l['page']<len(document)]
    print('Broken links', broken[:5], 'Unresolved labels', [i+1 for i,t in enumerate(pages) if '??' in t])
    for n in [5,9,11,13,15]:
        print(n, '11 December 2026' in pages[n-1] or '11 Desember 2026' in pages[n-1])
    for n in [17,18]:
        print(n,len(pages[n-1]),pages[n-1][:17],pages[n-1][-103:])
    markers=['26 December 2026','26 Desember 2026','1,171','1.171','85.23%','85,23%','0.5893','0,5893','131 draws','131 kali','92.02%','92,02%','Table 3.1:', 'Tabel 3.1:', 'Table 5.1:', 'Tabel 5.1:']
    print({key:[i+1 for i,t in enumerate(pages) if key in t and i>24][:6] for key in markers if any(key in t for t in pages)})
    for i,t in enumerate(pages):
        if i>24 and re.search(r'(?:Table|Tabel) (?:3\.1|5\.1):',t):
            page=document[i]
            box=page.search_for('Table 3.1:' if 'Table 3.1:' in t else 'Tabel 3.1:') or page.search_for('Table 5.1:' if 'Table 5.1:' in t else 'Tabel 5.1:')
            top=box[0].y0-4 if box else 55
            page.get_pixmap(clip=pdf.Rect(65,top,550,min(top+500,735)),matrix=pdf.Matrix(1.3,1.3)).save(output/f'check-{i+1}.png')
    if '--strict' in sys.argv:
        assert not broken and not warnings and not any('??' in t for t in pages)
        assert all('11 December 2026' in pages[n-1] or '11 Desember 2026' in pages[n-1] for n in [5,9,11,13,15])
        assert all('90.26%' in t or '90,26%' in t for t in pages[16:18])
        assert any('1,171' in t or '1.171' in t for t in pages[26:35])

