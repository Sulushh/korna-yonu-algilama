"""FSD50K içinden ek eğitim kayıtlarını seçer (sel.csv). Önce FSD50K.metadata ve FSD50K.ground_truth
arşivleri data/FSD50K altına açılmalıdır.  python -m src.kayit_f1.fsd50k.sec"""
import json,csv,random
random.seed(1); L=[]
HARD=['Siren','Train','Brass_instrument','Trumpet','Accordion','Harmonica','Organ','Church_bell','Ringtone','Doorbell','Bicycle_bell','Traffic_noise_and_roadway_noise','Car_passing_by','Bus','Truck','Motorcycle','Idling','Accelerating_and_revving_and_vroom','Screech','Boat_and_Water_vehicle','Fowl','Livestock_and_farm_animals_and_working_animals','Shout','Screaming','Buzz','Speech_synthesizer','Singing','Wind','Rain','Gull_and_seagull','Subway_and_metro_and_underground','Power_tool','Child_speech_and_kid_speaking','Dog','Music','Speech','Squeak','Alarm','Aircraft','Electric_guitar']
for sp in ('dev','eval'):
    info=json.load(open(f'data/FSD50K/FSD50K.metadata/{sp}_clips_info_FSD50K.json')); used=set()
    rows=list(csv.DictReader(open(f'data/FSD50K/FSD50K.ground_truth/{sp}.csv'))); random.shuffle(rows)
    for r in rows:
        lic=info[r['fname']]['license']; nc='by-nc' in lic or 'sampling' in lic; lb=r['labels'].split(',')
        if any('horn' in l and 'Vehicle_horn' in l for l in lb):
            L.append((sp,r['fname'],'horn',lic,r['labels'])); used.add(r['fname'])
    for c in HARD:
        n=0
        for r in rows:
            lic=info[r['fname']]['license']
            if r['fname'] in used or 'by-nc' in lic or 'sampling' in lic or c not in r['labels'].split(','): continue
            L.append((sp,r['fname'],c,lic,r['labels'])); used.add(r['fname']); n+=1
            if n>=(45 if sp=='dev' else 20): break
csv.writer(open('src/kayit_f1/fsd50k/sel.csv','w')).writerows(L); print(len(L))
