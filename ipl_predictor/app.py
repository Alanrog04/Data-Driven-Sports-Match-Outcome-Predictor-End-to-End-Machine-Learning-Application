"""
Sports Predictor — Cricket (IPL) + Tennis (ATP)
Run: python app.py  →  http://localhost:5000   

Folder structure:
  ipl_data/         ← Cricsheet IPL YAML files
  tennis_data/      ← Jeff Sackmann atp_matches_YYYY.csv files
"""

import os, yaml, warnings, glob
import pandas as pd
import numpy as np
from collections import defaultdict
from flask import Flask, render_template, jsonify, request
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.calibration import CalibratedClassifierCV
warnings.filterwarnings("ignore")

app = Flask(__name__)

CRICKET_DIR = os.path.join(os.path.dirname(__file__), "ipl_data")
TENNIS_DIR = os.path.join(os.path.dirname(__file__), "ATP_dataset", "tennis_atp")

# ═══════════════════════════════════════════════════════════════
# IPL 2026 SQUADS 
# ═══════════════════════════════════════════════════════════════
IPL_2026_SQUADS = {
    "Royal Challengers Bengaluru": ["Rajat Patidar","Devdutt Padikkal","Virat Kohli","Phil Salt","Jitesh Sharma","Jordan Cox","Krunal Pandya","Swapnil Singh","Tim David","Romario Shepherd","Jacob Bethell","Venkatesh Iyer","Satvik Deswal","Mangesh Yadav","Vicky Ostwal","Vihaan Malhotra","Kanishk Chouhan","Josh Hazlewood","Rasikh Dar","Suyash Sharma","Bhuvneshwar Kumar","Nuwan Thushara","Abhinandan Singh","Jacob Duffy","Yash Dayal"],
    "Chennai Super Kings": ["Ruturaj Gaikwad","MS Dhoni","Sanju Samson","Dewald Brevis","Ayush Mhatre","Kartik Sharma","Sarfaraz Khan","Urvil Patel","Anshul Kamboj","Jamie Overton","Ramakrishna Ghosh","Prashant Veer","Matthew Short","Aman Khan","Zak Foulkes","Shivam Dube","Khaleel Ahmed","Noor Ahmad","Mukesh Choudhary","Nathan Ellis","Shreyas Gopal","Gurjapneet Singh","Akeal Hosein","Matt Henry","Rahul Chahar"],
    "Delhi Capitals": ["KL Rahul","Karun Nair","David Miller","Ben Duckett","Pathum Nissanka","Sahil Parakh","Prithvi Shaw","Abishek Porel","Tristan Stubbs","Axar Patel","Sameer Rizvi","Ashutosh Sharma","Vipraj Nigam","Ajay Mandal","Tripurana Vijay","Madhav Tiwari","Auqib Dar","Nitish Rana","Mitchell Starc","T Natarajan","Mukesh Kumar","Dushmantha Chameera","Lungisani Ngidi","Kyle Jamieson","Kuldeep Yadav"],
    "Gujarat Titans": ["Shubman Gill","Jos Buttler","Kumar Kushagra","Anuj Rawat","Tom Banton","Glenn Phillips","Nishant Sindhu","Washington Sundar","Mohd Arshad Khan","Sai Kishore","Jayant Yadav","Jason Holder","Sai Sudharsan","Shahrukh Khan","Kagiso Rabada","Mohammed Siraj","Prasidh Krishna","Manav Suthar","Gurnoor Singh Brar","Ishant Sharma","Ashok Sharma","Prithvi Raj Yarra","Luke Wood","Rahul Tewatia","Rashid Khan"],
    "Kolkata Knight Riders": ["Ajinkya Rahane","Rinku Singh","Angkrish Raghuvanshi","Manish Pandey","Cameron Green","Finn Allen","Tejasvi Singh","Rahul Tripathi","Tim Seifert","Rovman Powell","Anukul Roy","Sarthak Ranjan","Daksh Kamra","Rachin Ravindra","Ramandeep Singh","Vaibhav Arora","Matheesha Pathirana","Kartik Tyagi","Prashant Solanki","Akash Deep","Harshit Rana","Umran Malik","Sunil Narine","Varun Chakaravarthy"],
    "Lucknow Super Giants": ["Rishabh Pant","Aiden Markram","Himmat Singh","Matthew Breetzke","Mukul Choudhary","Akshat Raghuwanshi","Josh Inglis","Nicholas Pooran","Mitchell Marsh","Abdul Samad","Shahbaz Ahamad","Arshin Kulkarni","Wanindu Hasaranga","Ayush Badoni","Mohammad Shami","Avesh Khan","M Siddharth","Digvesh Singh","Akash Singh","Prince Yadav","Arjun Tendulkar","Anrich Nortje","Naman Tiwari","Mayank Yadav","Mohsin Khan"],
    "Mumbai Indians": ["Rohit Sharma","Surya Kumar Yadav","Robin Minz","Sherfane Rutherford","Ryan Rickelton","Quinton de Kock","Danish Malewar","Tilak Varma","Hardik Pandya","Naman Dhir","Mitchell Santner","Raj Angad Bawa","Atharva Ankolekar","Mayank Rawat","Corbin Bosch","Will Jacks","Shardul Thakur","Trent Boult","Mayank Markande","Deepak Chahar","Ashwani Kumar","Raghu Sharma","Mohammad Izhar","Allah Ghazanfar","Jasprit Bumrah"],
    "Punjab Kings": ["Shreyas Iyer","Nehal Wadhera","Vishnu Vinod","Harnoor Pannu","Pyla Avinash","Prabhsimran Singh","Shashank Singh","Marcus Stoinis","Harpreet Brar","Marco Jansen","Azmatullah Omarzai","Priyansh Arya","Musheer Khan","Suryansh Shedge","Mitch Owen","Cooper Connolly","Ben Dwarshuis","Arshdeep Singh","Yuzvendra Chahal","Vyshak Vijaykumar","Yash Thakur","Xavier Bartlett","Pravin Dubey","Vishal Nishad","Lockie Ferguson"],
    "Rajasthan Royals": ["Riyan Parag","Shubham Dubey","Vaibhav Suryavanshi","Donovan Ferreira","Lhuan-dre Pretorius","Ravi Singh","Aman Rao Perala","Shimron Hetmyer","Yashasvi Jaiswal","Dhruv Jurel","Yudhvir Singh Charak","Ravindra Jadeja","Sam Curran","Jofra Archer","Tushar Deshpande","Kwena Maphaka","Ravi Bishnoi","Sushant Mishra","Yash Raj Punja","Vignesh Puthur","Brijesh Sharma","Adam Milne","Kuldeep Sen","Sandeep Sharma","Nandre Burger"],
    "Sunrisers Hyderabad": ["Ishan Kishan","Aniket Verma","Smaran Ravichandran","Salil Arora","Heinrich Klaasen","Travis Head","Harshal Patel","Kamindu Mendis","Harsh Dubey","Brydon Carse","Shivang Kumar","Liam Livingstone","Jack Edwards","Abhishek Sharma","Nitish Kumar Reddy","Pat Cummins","Zeeshan Ansari","Jaydev Unadkat","Eshan Malinga","Onkar Tarmale","Amit Kumar","Praful Hinge","Shivam Mavi"],
}

# Cricsheet name → squad name aliases
NAME_ALIASES = {
    "V Kohli":"Virat Kohli","RG Sharma":"Rohit Sharma","MS Dhoni":"MS Dhoni",
    "KL Rahul":"KL Rahul","JJ Bumrah":"Jasprit Bumrah","HH Pandya":"Hardik Pandya",
    "SK Yadav":"Surya Kumar Yadav","YS Chahal":"Yuzvendra Chahal",
    "RD Gaikwad":"Ruturaj Gaikwad","SV Samson":"Sanju Samson","RP Parag":"Riyan Parag",
    "YBK Jaiswal":"Yashasvi Jaiswal","B Sai Sudharsan":"Sai Sudharsan",
    "Q de Kock":"Quinton de Kock","JC Buttler":"Jos Buttler","SN Khan":"Sunil Narine",
    "PP Shaw":"Prithvi Shaw","RP Dube":"Shivam Dube","TR Curran":"Sam Curran",
    "RA Tripathi":"Rahul Tripathi","Rashid Khan":"Rashid Khan",
    "Mohammad Shami":"Mohammad Shami","Washington Sundar":"Washington Sundar",
    "Axar Patel":"Axar Patel","Kuldeep Yadav":"Kuldeep Yadav",
    "Arshdeep Singh":"Arshdeep Singh","Tilak Varma":"Tilak Varma",
    "T Natarajan":"T Natarajan","Avesh Khan":"Avesh Khan",
    "Deepak Chahar":"Deepak Chahar","Abdul Samad":"Abdul Samad",
}
REV_ALIASES = {v: k for k, v in NAME_ALIASES.items()}

def find_player(df, name):
    rows = df[df["player"] == name]
    if len(rows) > 0: return rows
    cs = REV_ALIASES.get(name)
    if cs:
        rows = df[df["player"] == cs]
        if len(rows) > 0: return rows
    last = name.split()[-1].lower()
    return df[df["player"].str.lower().str.endswith(last)]

# ═══════════════════════════════════════════════════════════════
# CRICKET — PARSE + FEATURES + TRAIN
# ═══════════════════════════════════════════════════════════════
def parse_cricket(data_dir):
    match_rows, bat_rows, bowl_rows = [], [], []
    files = sorted([f for f in os.listdir(data_dir) if f.endswith(".yaml")])
    print(f"  Parsing {len(files)} cricket YAML files...")
    for fname in files:
        try:
            with open(os.path.join(data_dir, fname)) as f: data = yaml.safe_load(f)
        except: continue
        info = data.get("info", {}); innings_list = data.get("innings", [])
        dates = info.get("dates", [None]); date = pd.Timestamp(dates[0]) if dates else pd.NaT
        teams = info.get("teams", [])
        if len(teams) < 2: continue
        outcome = info.get("outcome", {}); winner = outcome.get("winner")
        toss = info.get("toss", {}); venue = info.get("venue", "Unknown")
        season = date.year if not pd.isna(date) else 0
        mid = fname.replace(".yaml", "")
        match_rows.append({"match_id":mid,"date":date,"team1":teams[0],"team2":teams[1],
            "venue":venue,"toss_winner":toss.get("winner",""),"toss_decision":toss.get("decision",""),
            "winner":winner,"season":season})
        for inn_block in innings_list:
            for inn_key, inn_data in inn_block.items():
                bat_team = inn_data.get("team",""); bowl_team = teams[1] if bat_team==teams[0] else teams[0]
                inn_num = 1 if "1st" in inn_key else 2
                deliveries = inn_data.get("deliveries",[])
                br,bb,bo,bp_,bpos = defaultdict(int),defaultdict(int),defaultdict(int),{},{}
                wr,wb2,ww = defaultdict(int),defaultdict(int),defaultdict(int)
                pc = 1
                for delivery in deliveries:
                    for _,bd in delivery.items():
                        batsman=bd.get("batsman",""); bowler=bd.get("bowler","")
                        runs=bd.get("runs",{}); extras=bd.get("extras",{}); wicket=bd.get("wicket")
                        br[batsman]+=runs.get("batsman",0)
                        is_wide="wides" in extras
                        if not is_wide: bb[batsman]+=1; wb2[bowler]+=1
                        wr[bowler]+=runs.get("total",0)
                        if batsman not in bpos: bpos[batsman]=pc; pc+=1
                        if wicket:
                            kind=wicket.get("kind","")
                            if kind not in ("run out","retired hurt","obstructing the field"):
                                ww[bowler]+=1
                            po=wicket.get("player_out","")
                            if po: bo[po]=1
                total = sum(br.values())
                for p,r in br.items():
                    balls=bb.get(p,0); sr=round(r/balls*100,2) if balls>0 else 0
                    bat_rows.append({"match_id":mid,"date":date,"season":season,"player":p,
                        "team":bat_team,"opponent":bowl_team,"venue":venue,"innings":inn_num,
                        "batting_position":bpos.get(p,9),"runs":r,"balls_faced":balls,
                        "strike_rate":sr,"dismissed":bo.get(p,0),"total_inn_runs":total,"winner":winner})
                for p,w in ww.items():
                    ov=wb2.get(p,0)/6; eco=round(wr[p]/ov,2) if ov>0 else 0
                    bowl_rows.append({"match_id":mid,"date":date,"season":season,"player":p,
                        "team":bowl_team,"opponent":bat_team,"venue":venue,"innings":inn_num,
                        "wickets":w,"runs_given":wr[p],"balls_bowled":wb2.get(p,0),"economy":eco,"winner":winner})
    return pd.DataFrame(match_rows), pd.DataFrame(bat_rows), pd.DataFrame(bowl_rows)

def ew(n, d=0.85):
    arr = np.array([d**i for i in range(n-1,-1,-1)])
    return arr / arr.sum()

def wm(series, d=0.85, default=0):
    a = series.values
    if len(a)==0: return default
    w = np.array([d**i for i in range(len(a)-1,-1,-1)])
    return float(np.average(a, weights=w))

def rolling_bat(df, window=8):
    df = df.sort_values("date").copy(); recs = []
    for idx, row in df.iterrows():
        p,opp,venue,cut = row["player"],row["opponent"],row["venue"],row["date"]
        past = df[(df["player"]==p)&(df["date"]<cut)]
        pn = past.tail(window); po = past[past["opponent"]==opp]; pv = past[past["venue"]==venue]
        sm = lambda s,d: float(s.mean()) if len(s)>0 else d
        trend = float(np.polyfit(np.arange(len(pn)),pn["runs"].values,1)[0]) if len(pn)>=3 else 0.0
        recs.append({"idx":idx,"career_matches":len(past),"career_avg_runs":sm(past["runs"],18),
            "career_avg_sr":sm(past["strike_rate"],120),"career_avg_balls":sm(past["balls_faced"],15),
            "form_avg_runs":wm(pn["runs"],default=18),"form_avg_sr":wm(pn["strike_rate"],default=120),
            "form_consistency":float(pn["runs"].std()) if len(pn)>1 else 20.0,"form_trend":trend,
            "last3_avg_runs":sm(past.tail(3)["runs"],18),"h2h_avg_runs":sm(po["runs"],18),
            "h2h_avg_sr":sm(po["strike_rate"],120),"h2h_matches":len(po),
            "venue_avg_runs":sm(pv["runs"],18),"venue_avg_sr":sm(pv["strike_rate"],120)})
    return df.join(pd.DataFrame(recs).set_index("idx"))

def rolling_bowl(df, window=8):
    df = df.sort_values("date").copy(); recs = []
    for idx, row in df.iterrows():
        p,opp,venue,cut = row["player"],row["opponent"],row["venue"],row["date"]
        past = df[(df["player"]==p)&(df["date"]<cut)]
        pn = past.tail(window); po = past[past["opponent"]==opp]; pv = past[past["venue"]==venue]
        sm = lambda s,d: float(s.mean()) if len(s)>0 else d
        trend = float(np.polyfit(np.arange(len(pn)),pn["wickets"].values,1)[0]) if len(pn)>=3 else 0.0
        recs.append({"idx":idx,"career_matches":len(past),"career_avg_wickets":sm(past["wickets"],1.0),
            "career_avg_economy":sm(past["economy"],8.5),"form_avg_wickets":wm(pn["wickets"],default=1.0),
            "form_avg_economy":wm(pn["economy"],default=8.5),"form_trend":trend,
            "last3_avg_wickets":sm(past.tail(3)["wickets"],1.0),"h2h_avg_wickets":sm(po["wickets"],1.0),
            "h2h_avg_economy":sm(po["economy"],8.5),"venue_avg_wickets":sm(pv["wickets"],1.0),
            "venue_avg_economy":sm(pv["economy"],8.5)})
    return df.join(pd.DataFrame(recs).set_index("idx"))

def build_match_feats(mdf, bdf, window=5):
    mdf = mdf.sort_values("date").copy()
    inn1 = bdf[bdf["innings"]==1].groupby("match_id")["runs"].sum().reset_index().rename(columns={"runs":"first_inn_total"})
    mdf = mdf.merge(inn1, on="match_id", how="left")
    recs = []
    for _, row in mdf.iterrows():
        t1,t2,cut,venue = row["team1"],row["team2"],row["date"],row["venue"]
        def ts(team):
            past = mdf[(mdf["date"]<cut)&((mdf["team1"]==team)|(mdf["team2"]==team))].tail(window)
            if not len(past): return {"wr":.5,"wwr":.5,"as":160,"ac":160}
            wins=(past["winner"]==team); wf=wins.astype(float).values
            w=np.array([0.85**i for i in range(len(wf)-1,-1,-1)])
            bm=past[past["team1"]==team]["match_id"].tolist()
            sc=bdf[(bdf["match_id"].isin(bm))&(bdf["innings"]==1)].groupby("match_id")["runs"].sum()
            cm=past[past["team2"]==team]["match_id"].tolist()
            cc=bdf[(bdf["match_id"].isin(cm))&(bdf["innings"]==1)].groupby("match_id")["runs"].sum()
            return {"wr":wins.mean(),"wwr":float(np.average(wf,weights=w/w.sum())),
                "as":float(sc.mean()) if len(sc)>0 else 160,"ac":float(cc.mean()) if len(cc)>0 else 160}
        s1=ts(t1); s2=ts(t2)
        h2h=mdf[(mdf["date"]<cut)&(((mdf["team1"]==t1)&(mdf["team2"]==t2))|((mdf["team1"]==t2)&(mdf["team2"]==t1)))]
        hr=(h2h["winner"]==t1).mean() if len(h2h)>0 else .5
        hw_v=(h2h["winner"]==t1).astype(float)
        hw=float(np.average(hw_v.values,weights=(np.array([0.85**i for i in range(len(hw_v)-1,-1,-1)])/max(len(hw_v),1)))) if len(hw_v)>0 else .5
        vs=mdf[(mdf["date"]<cut)&(mdf["venue"]==venue)]["first_inn_total"].dropna()
        recs.append({"match_id":row["match_id"],"t1_wr":s1["wr"],"t1_wwr":s1["wwr"],"t1_as":s1["as"],"t1_ac":s1["ac"],
            "t2_wr":s2["wr"],"t2_wwr":s2["wwr"],"t2_as":s2["as"],"t2_ac":s2["ac"],"h2h_r":hr,"h2h_w":hw,
            "venue_as":float(vs.mean()) if len(vs)>0 else 160,"toss_adv":1 if row["toss_winner"]==t1 else 0,
            "toss_fld":1 if row["toss_decision"]=="field" else 0})
    feat=pd.DataFrame(recs); merged=mdf.merge(feat,on="match_id",how="left")
    if "season" not in merged.columns: merged["season"]=mdf["season"].values
    return merged

CMF = ["t1_wr","t1_wwr","t1_as","t1_ac","t2_wr","t2_wwr","t2_as","t2_ac","h2h_r","h2h_w","venue_as","toss_adv","toss_fld","season"]
BF  = ["career_matches","career_avg_runs","career_avg_sr","career_avg_balls","form_avg_runs","form_avg_sr","form_consistency","form_trend","last3_avg_runs","h2h_avg_runs","h2h_avg_sr","h2h_matches","venue_avg_runs","venue_avg_sr","batting_position"]
WF  = ["career_matches","career_avg_wickets","career_avg_economy","form_avg_wickets","form_avg_economy","form_trend","last3_avg_wickets","h2h_avg_wickets","h2h_avg_economy","venue_avg_wickets","venue_avg_economy"]

def train_cricket(mdf, bdf, wdf):
    T={}; S={}
    df=mdf.dropna(subset=CMF+["winner","team1"]); df=df[df["winner"].notna()]
    X=df[CMF]; y=(df["winner"]==df["team1"]).astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    base=GradientBoostingClassifier(n_estimators=400,learning_rate=.04,max_depth=4,subsample=.8,min_samples_leaf=8,random_state=42)
    wm_=Pipeline([("sc",StandardScaler()),("clf",CalibratedClassifierCV(base,cv=5,method="isotonic"))])
    wm_.fit(Xtr,ytr)
    cvs=cross_val_score(Pipeline([("sc",StandardScaler()),("clf",GradientBoostingClassifier(n_estimators=200,random_state=42))]),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring="accuracy")
    T["winner"]=wm_; S["winner"]={"accuracy":round(accuracy_score(yte,wm_.predict(Xte)),3),"cv_mean":round(cvs.mean(),3),"cv_std":round(cvs.std(),3)}
    df2=mdf.dropna(subset=CMF+["first_inn_total"]); X2,y2=df2[CMF],df2["first_inn_total"]
    X2tr,X2te,y2tr,y2te=train_test_split(X2,y2,test_size=.2,random_state=42)
    sm=Pipeline([("sc",StandardScaler()),("reg",GradientBoostingRegressor(n_estimators=400,learning_rate=.04,max_depth=4,subsample=.8,loss="huber",random_state=42))])
    sm.fit(X2tr,y2tr); T["score"]=sm; S["score"]={"mae":round(mean_absolute_error(y2te,sm.predict(X2te)),1)}
    bd=bdf.dropna(subset=BF+["runs"]); bd=bd[bd["career_matches"]>=3]
    Xb,yr,ys=bd[BF],bd["runs"],bd["strike_rate"]
    Xbtr,Xbte,yrtr,yrte=train_test_split(Xb,yr,test_size=.2,random_state=42)
    _,_,ystr,yste=train_test_split(Xb,ys,test_size=.2,random_state=42)
    rm=Pipeline([("sc",StandardScaler()),("reg",GradientBoostingRegressor(n_estimators=400,learning_rate=.04,max_depth=4,subsample=.8,loss="huber",random_state=42))]); rm.fit(Xbtr,yrtr)
    res=np.abs(yrtr-rm.predict(Xbtr))
    stm=Pipeline([("sc",StandardScaler()),("reg",GradientBoostingRegressor(n_estimators=100,random_state=42))]); stm.fit(Xbtr,res)
    srm=Pipeline([("sc",StandardScaler()),("reg",GradientBoostingRegressor(n_estimators=200,learning_rate=.05,max_depth=3,random_state=42))]); srm.fit(Xbtr,ystr)
    T["runs"]=rm; T["std"]=stm; T["sr"]=srm; S["batting"]={"runs_mae":round(mean_absolute_error(yrte,rm.predict(Xbte)),1)}
    wd=wdf.dropna(subset=WF+["wickets"]); wd=wd[wd["career_matches"]>=3]
    Xw,yw=wd[WF],wd["wickets"]; Xwtr,Xwte,ywtr,ywte=train_test_split(Xw,yw,test_size=.2,random_state=42)
    wkt=Pipeline([("sc",StandardScaler()),("reg",GradientBoostingRegressor(n_estimators=300,learning_rate=.04,max_depth=3,subsample=.8,loss="huber",random_state=42))]); wkt.fit(Xwtr,ywtr)
    T["wickets"]=wkt; S["bowling"]={"mae":round(mean_absolute_error(ywte,np.clip(wkt.predict(Xwte),0,5)),3)}
    return T, S

# ═══════════════════════════════════════════════════════════════
# TENNIS — PARSE + FEATURES + TRAIN
# ═══════════════════════════════════════════════════════════════
def parse_tennis(data_dir):
    """Load only atp_matches_YYYY.csv (year files) from Jeff Sackmann's dataset."""
    import re
    all_files = sorted(glob.glob(os.path.join(data_dir, "atp_matches_*.csv")))
    # Only keep files that match atp_matches_YYYY.csv (4-digit year, nothing else)
    files = [f for f in all_files if re.search(r'atp_matches_\d{4}\.csv$', f)]
    if not files:
        print("  ⚠️  No tennis CSV files found in tennis_data/")
        return pd.DataFrame()
    print(f"  Parsing {len(files)} tennis CSV files (main tour only)...")
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            if "tourney_date" in df.columns and "winner_name" in df.columns:
                dfs.append(df)
        except: continue
    if not dfs: return pd.DataFrame()
    raw = pd.concat(dfs, ignore_index=True)

    # Parse date
    raw["date"] = pd.to_datetime(raw["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")
    raw = raw[raw["date"].notna()].copy()
    raw = raw.sort_values("date").reset_index(drop=True)

    # Standardise surface
    raw["surface"] = raw["surface"].fillna("Hard").str.strip()

    # Key columns we need
    keep = ["date","tourney_name","surface","round",
            "winner_name","loser_name",
            "winner_rank","loser_rank",
            "winner_age","loser_age",
            "w_ace","l_ace","w_df","l_df",
            "w_svp","l_svp","w_1stIn","l_1stIn",
            "w_bpSaved","l_bpSaved","w_bpFaced","l_bpFaced",
            "best_of","score"]
    available = [c for c in keep if c in raw.columns]
    raw = raw[available].copy()

    # Fill missing rank with high number (unranked)
    for col in ["winner_rank","loser_rank"]:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(500)

    print(f"  Tennis records: {len(raw):,} matches")
    return raw

def build_tennis_features(raw, window=10):
    """Fast vectorized tennis feature engineering — no row loops."""
    if raw.empty: return pd.DataFrame(), pd.DataFrame()

    # Build long format vectorized
    def make_side(role):
        opp = "loser" if role=="winner" else "winner"
        d = pd.DataFrame()
        d["date"]     = raw["date"]
        d["player"]   = raw[f"{role}_name"]
        d["opponent"] = raw[f"{opp}_name"]
        d["surface"]  = raw["surface"].fillna("Hard")
        d["won"]      = 1 if role=="winner" else 0
        pfx = "w" if role=="winner" else "l"
        d["rank"]     = pd.to_numeric(raw.get(f"{role}_rank",   500), errors="coerce").fillna(500)
        d["age"]      = pd.to_numeric(raw.get(f"{role}_age",    25),  errors="coerce").fillna(25)
        d["aces"]     = pd.to_numeric(raw.get(f"{pfx}_ace",     np.nan), errors="coerce")
        d["svp"]      = pd.to_numeric(raw.get(f"{pfx}_svp",     np.nan), errors="coerce")
        d["bp_saved"] = pd.to_numeric(raw.get(f"{pfx}_bpSaved", np.nan), errors="coerce")
        d["bp_faced"] = pd.to_numeric(raw.get(f"{pfx}_bpFaced", np.nan), errors="coerce")
        return d

    long = pd.concat([make_side("winner"), make_side("loser")], ignore_index=True)
    long = long.sort_values(["player","date"]).reset_index(drop=True)
    long["bp_save_rate"] = long["bp_saved"] / long["bp_faced"].replace(0, np.nan)

    print(f"  Building rolling features for {long['player'].nunique():,} players ({len(long):,} rows)...")

    grp = long.groupby("player", sort=False)

    long["career_matches"]   = grp.cumcount()
    long["career_win_rate"]  = grp["won"].transform(lambda x: x.shift(1).expanding().mean()).fillna(0.5)
    long["career_aces"]      = grp["aces"].transform(lambda x: x.shift(1).expanding().mean()).fillna(5.0)
    long["career_svp"]       = grp["svp"].transform(lambda x: x.shift(1).expanding().mean()).fillna(60.0)
    long["avg_rank"]         = grp["rank"].transform(lambda x: x.shift(1).expanding().mean()).fillna(200)
    long["career_bp_save"]   = grp["bp_save_rate"].transform(lambda x: x.shift(1).expanding().mean()).fillna(0.55)

    long["form_win_rate"]    = grp["won"].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean()).fillna(0.5)
    long["weighted_win_rate"]= long["form_win_rate"]
    long["last3_win_rate"]   = grp["won"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean()).fillna(0.5)
    long["form_aces"]        = grp["aces"].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean()).fillna(5.0)
    long["form_svp"]         = grp["svp"].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean()).fillna(60.0)
    long["form_bp_save"]     = grp["bp_save_rate"].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean()).fillna(0.55)

    long["form_trend"] = grp["won"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=3).apply(
            lambda v: float(np.polyfit(np.arange(len(v)), v, 1)[0]), raw=True
        )
    ).fillna(0.0)

    surf_grp = long.groupby(["player","surface"], sort=False)
    long["surface_win_rate"] = surf_grp["won"].transform(lambda x: x.shift(1).expanding().mean()).fillna(0.5)
    long["surface_weighted"] = long["surface_win_rate"]
    long["surface_svp"]      = surf_grp["svp"].transform(lambda x: x.shift(1).expanding().mean()).fillna(60.0)

    h2h_grp = long.groupby(["player","opponent"], sort=False)
    long["h2h_win_rate"] = h2h_grp["won"].transform(lambda x: x.shift(1).expanding().mean()).fillna(0.5)
    long["h2h_matches"]  = h2h_grp.cumcount()

    long = long.sort_values("date").reset_index(drop=True)
    print(f"  Tennis features done!")
    return long, long

TF = ["p1_career_matches","p1_weighted_win_rate","p1_surface_win_rate","p1_surface_weighted",
      "p1_form_win_rate","p1_form_trend","p1_h2h_win_rate","p1_h2h_matches",
      "p1_career_aces","p1_form_aces","p1_career_svp","p1_form_svp","p1_surface_svp",
      "p1_career_bp_save","p1_form_bp_save","p1_avg_rank","p1_rank","p1_age",
      "p2_career_matches","p2_weighted_win_rate","p2_surface_win_rate","p2_surface_weighted",
      "p2_form_win_rate","p2_form_trend","p2_h2h_win_rate","p2_h2h_matches",
      "p2_career_aces","p2_form_aces","p2_career_svp","p2_form_svp","p2_surface_svp",
      "p2_career_bp_save","p2_form_bp_save","p2_avg_rank","p2_rank","p2_age",
      "rank_diff","surface_enc","best_of"]

def build_tennis_match_features(player_df, raw):
    """Build match features directly from raw CSV using player_df for features."""
    if player_df.empty or raw.empty: return pd.DataFrame()
    surface_map = {"Hard":0,"Clay":1,"Grass":2,"Carpet":3}

    feat_cols = ["career_matches","weighted_win_rate","surface_win_rate","surface_weighted",
                 "form_win_rate","form_trend","h2h_win_rate","h2h_matches",
                 "career_aces","form_aces","career_svp","form_svp","surface_svp",
                 "career_bp_save","form_bp_save","avg_rank","rank","age"]
    fc = [c for c in feat_cols if c in player_df.columns]

    # Get last known features per player (snapshot at end of dataset)
    last_feats = player_df.sort_values("date").groupby("player").last().reset_index()

    rows = []
    # Sample every 5th match for speed (still 15k+ rows)
    raw_sample = raw.iloc[::5].copy()
    for _, m in raw_sample.iterrows():
        w, l = m["winner_name"], m["loser_name"]
        wf = last_feats[last_feats["player"]==w]
        lf = last_feats[last_feats["player"]==l]
        if len(wf)==0 or len(lf)==0: continue
        wr = wf.iloc[0]; lr = lf.iloc[0]
        row = {}
        for c in fc:
            row[f"p1_{c}"] = float(wr[c]) if c in wr.index and not pd.isna(wr[c]) else 0.0
            row[f"p2_{c}"] = float(lr[c]) if c in lr.index and not pd.isna(lr[c]) else 0.0
        row["rank_diff"]   = row.get("p1_rank",200) - row.get("p2_rank",200)
        row["surface_enc"] = surface_map.get(str(m.get("surface","Hard")), 0)
        row["best_of"]     = float(m.get("best_of", 3))
        rows.append(row)

    result = pd.DataFrame(rows)
    print(f"  Match features built: {len(result):,} rows")
    return result

def train_tennis(match_feat_df):
    if match_feat_df.empty: return {}, {}
    avail = [c for c in TF if c in match_feat_df.columns]
    df = match_feat_df.dropna(subset=avail).copy()
    if len(df) < 100: return {}, {}
    X = df[avail]; y = np.ones(len(df), dtype=int)  # p1 is always winner in training
    # Augment: also flip p1/p2 with label 0 to balance
    df2 = df.copy()
    p1_cols = [c for c in avail if c.startswith("p1_")]
    p2_cols = [c for c in avail if c.startswith("p2_")]
    for c1,c2 in zip(p1_cols,p2_cols):
        df2[c1], df2[c2] = df[c2].values, df[c1].values
    df2["rank_diff"] = -df["rank_diff"].values
    X2 = df2[avail]; y2 = np.zeros(len(df2), dtype=int)
    Xa = pd.concat([X,X2]); ya = np.concatenate([y,y2])
    Xtr,Xte,ytr,yte = train_test_split(Xa,ya,test_size=.2,stratify=ya,random_state=42)
    base = GradientBoostingClassifier(n_estimators=400,learning_rate=.04,max_depth=4,subsample=.8,min_samples_leaf=8,random_state=42)
    model = Pipeline([("sc",StandardScaler()),("clf",CalibratedClassifierCV(base,cv=5,method="isotonic"))])
    model.fit(Xtr,ytr)
    acc = accuracy_score(yte,model.predict(Xte))
    cvs = cross_val_score(Pipeline([("sc",StandardScaler()),("clf",GradientBoostingClassifier(n_estimators=200,random_state=42))]),Xa,ya,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring="accuracy")
    return {"winner":model, "avail_features":avail}, {"accuracy":round(acc,3),"cv_mean":round(cvs.mean(),3),"cv_std":round(cvs.std(),3)}

# ═══════════════════════════════════════════════════════════════
# GLOBALS
# ═══════════════════════════════════════════════════════════════
C = {}   # cricket models + data
T = {}   # tennis models + data

def initialize():
    global C, T

    # ── CRICKET ──
    print("🏏 [CRICKET] Parsing YAML files...")
    md, bd, wd = parse_cricket(CRICKET_DIR)
    print("🏏 [CRICKET] Engineering features...")
    C["matches"]  = build_match_feats(md, bd)
    C["batting"]  = rolling_bat(bd)
    C["bowling"]  = rolling_bowl(wd)
    print("🏏 [CRICKET] Training models...")
    C["models"], C["stats"] = train_cricket(C["matches"], C["batting"], C["bowling"])
    print("✅ Cricket ready!")

    # ── TENNIS ──
    print("🎾 [TENNIS] Parsing CSV files...")
    raw_tennis = parse_tennis(TENNIS_DIR)
    if not raw_tennis.empty and len(raw_tennis) > 100:
        print("🎾 [TENNIS] Engineering features...")
        player_df, long_df = build_tennis_features(raw_tennis)
        T["player_df"] = player_df
        T["long_df"]   = long_df
        T["raw"]       = raw_tennis
        print("🎾 [TENNIS] Building match features...")
        match_feat_df  = build_tennis_match_features(player_df, raw_tennis)
        T["match_feats"] = match_feat_df
        print("🎾 [TENNIS] Training models...")
        models, stats  = train_tennis(match_feat_df)
        T["models"] = models
        T["stats"]  = stats
        T["players"] = sorted(player_df["player"].dropna().unique().tolist())
        T["surfaces"] = sorted(raw_tennis["surface"].dropna().unique().tolist())
        print("✅ Tennis ready!")
    else:
        T["players"] = []
        T["surfaces"] = ["Hard","Clay","Grass"]
        T["models"] = {}
        T["stats"] = {}
        print("⚠️  Tennis skipped — no CSV files found in tennis_data/")

# ═══════════════════════════════════════════════════════════════
# ROUTES — SHARED
# ═══════════════════════════════════════════════════════════════
@app.route("/")
def index(): return render_template("index.html")

# ═══════════════════════════════════════════════════════════════
# ROUTES — CRICKET
# ═══════════════════════════════════════════════════════════════
@app.route("/api/cricket/teams")
def cricket_teams(): return jsonify(sorted(IPL_2026_SQUADS.keys()))

@app.route("/api/cricket/venues")
def cricket_venues(): return jsonify(sorted(C["matches"]["venue"].dropna().unique().tolist()))

@app.route("/api/cricket/squad")
def cricket_squad():
    team = request.args.get("team","")
    squad = IPL_2026_SQUADS.get(team, [])
    result = []
    for player in squad:
        br = find_player(C["batting"], player)
        wr = find_player(C["bowling"], player)
        hb = len(br)>0; hw = len(wr)>0
        result.append({"name":player,"has_data":hb or hw,"is_batter":hb,"is_bowler":hw,
            "innings":int(br["career_matches"].max()) if hb else 0,
            "bowl_matches":int(wr["career_matches"].max()) if hw else 0})
    return jsonify(result)

@app.route("/api/cricket/predict", methods=["POST"])
def cricket_predict():
    data = request.json
    team1=data["team1"]; team2=data["team2"]; venue=data["venue"]
    toss_win=data["toss_winner"]; toss_dec=data["toss_decision"]
    lineup1=data.get("lineup1",[]); lineup2=data.get("lineup2",[])
    mdf = C["matches"]
    recent = mdf.dropna(subset=CMF).sort_values("date")
    def lat(t):
        r = recent[(recent["team1"]==t)|(recent["team2"]==t)]
        return r.iloc[-1] if len(r)>0 else recent.iloc[-1]
    r1=lat(team1); r2=lat(team2)
    mf={"t1_wr":float(r1["t1_wr"]),"t1_wwr":float(r1["t1_wwr"]),"t1_as":float(r1["t1_as"]),"t1_ac":float(r1["t1_ac"]),
        "t2_wr":float(r2["t2_wr"]),"t2_wwr":float(r2["t2_wwr"]),"t2_as":float(r2["t2_as"]),"t2_ac":float(r2["t2_ac"]),
        "h2h_r":float(r1.get("h2h_r",.5)),"h2h_w":float(r1.get("h2h_w",.5)),
        "venue_as":float(r1.get("venue_as",160)),"toss_adv":1 if toss_win==team1 else 0,
        "toss_fld":1 if toss_dec=="field" else 0,"season":2026}
    X=pd.DataFrame([mf])[CMF]; wp=C["models"]["winner"].predict_proba(X)[0]
    sc=float(C["models"]["score"].predict(X)[0])
    win_margin=abs(wp[1]-.5)*2; c1=win_margin*40
    form_gap=abs(mf["t1_wwr"]-mf["t2_wwr"]); c2=min(form_gap*60,20)
    h2h_edge=abs(mf["h2h_w"]-.5)*2; c3=min(h2h_edge*40,15)
    lineup_all=lineup1+lineup2
    dc=sum(1 for p in lineup_all if len(find_player(C["batting"],p))>0 or len(find_player(C["bowling"],p))>0)
    c4=(dc/max(len(lineup_all),1))*15
    c5=min(mdf[mdf["venue"]==venue].shape[0]/30,1.0)*10
    conf=round(min(max(c1+c2+c3+c4+c5+25,30),95),1)
    def bp(player):
        rows=find_player(C["batting"],player).dropna(subset=BF)
        if len(rows)==0: return {"player":player,"no_data":True,"pred_runs":"N/A","runs_low":"?","runs_high":"?","pred_sr":"N/A","career_avg":"No IPL data","form_avg":"—","h2h_avg":"—","venue_avg":"—","form_trend":0,"trend_label":"New player","career_matches":0,"last3":"—"}
        row=rows.iloc[-1]; Xp=pd.DataFrame([row[BF].to_dict()])[BF]
        runs=float(C["models"]["runs"].predict(Xp)[0]); sr=float(C["models"]["sr"].predict(Xp)[0])
        std=max(8.0,float(C["models"]["std"].predict(Xp)[0])); margin=int(std*1.3); tr=row["form_trend"]
        return {"player":player,"no_data":False,"pred_runs":int(round(runs)),"runs_low":max(0,int(runs)-margin),"runs_high":int(runs)+margin,"pred_sr":round(sr,1),"career_avg":round(row["career_avg_runs"],1),"form_avg":round(row["form_avg_runs"],1),"h2h_avg":round(row["h2h_avg_runs"],1),"venue_avg":round(row["venue_avg_runs"],1),"form_trend":round(float(tr),2),"trend_label":"📈 In form" if tr>1 else("📉 Out of form" if tr<-1 else "➡️ Steady"),"career_matches":int(row["career_matches"]),"last3":round(row["last3_avg_runs"],1)}
    def wp2(player):
        rows=find_player(C["bowling"],player).dropna(subset=WF)
        if len(rows)==0: return {"player":player,"no_data":True,"pred_wickets":"N/A","wkts_low":"?","wkts_high":"?","career_avg_wkts":"No data","form_avg_wkts":"—","career_economy":"—","form_economy":"—","form_trend":0,"trend_label":"New player","career_matches":0,"last3":"—"}
        row=rows.iloc[-1]; Xp=pd.DataFrame([row[WF].to_dict()])[WF]
        wkts=float(np.clip(C["models"]["wickets"].predict(Xp)[0],0,5)); tr=row["form_trend"]
        return {"player":player,"no_data":False,"pred_wickets":round(wkts,1),"wkts_low":max(0,int(wkts)-1),"wkts_high":min(5,int(wkts)+1),"career_avg_wkts":round(row["career_avg_wickets"],2),"form_avg_wkts":round(row["form_avg_wickets"],2),"career_economy":round(row["career_avg_economy"],2),"form_economy":round(row["form_avg_economy"],2),"h2h_avg_wkts":round(row["h2h_avg_wickets"],2),"form_trend":round(float(tr),2),"trend_label":"📈 In form" if tr>0.1 else("📉 Losing wickets" if tr<-0.1 else "➡️ Steady"),"career_matches":int(row["career_matches"]),"last3":round(row["last3_avg_wickets"],2)}
    reasons=[]
    if mf["t1_wwr"]>mf["t2_wwr"]: reasons.append(f"{team1} has stronger recent form — {round(mf['t1_wwr']*100,1)}% weighted win rate vs {round(mf['t2_wwr']*100,1)}%")
    else: reasons.append(f"{team2} has stronger recent form — {round(mf['t2_wwr']*100,1)}% weighted win rate vs {round(mf['t1_wwr']*100,1)}%")
    if mf["h2h_w"]>0.55: reasons.append(f"{team1} leads H2H — {round(mf['h2h_w']*100,1)}% (recent weighted)")
    elif mf["h2h_w"]<0.45: reasons.append(f"{team2} leads H2H — {round((1-mf['h2h_w'])*100,1)}% (recent weighted)")
    else: reasons.append("Head-to-head record is evenly balanced")
    reasons.append(f"{toss_win} won toss → chose to {toss_dec}")
    reasons.append(f"Venue avg 1st innings: {int(mf['venue_as'])} runs")
    return jsonify({"team1":team1,"team2":team2,"team1_win_pct":round(wp[1]*100,1),"team2_win_pct":round(wp[0]*100,1),
        "confidence":conf,"predicted_score":int(round(sc)),"score_low":int(sc)-14,"score_high":int(sc)+14,
        "reasons":reasons,"t1_players":[bp(p) for p in lineup1],"t2_players":[bp(p) for p in lineup2],
        "t1_bowlers":[wp2(p) for p in lineup1],"t2_bowlers":[wp2(p) for p in lineup2],"model_stats":C["stats"]})

# ═══════════════════════════════════════════════════════════════
# ROUTES — TENNIS
# ═══════════════════════════════════════════════════════════════
@app.route("/api/tennis/players")
def tennis_players():
    q = request.args.get("q","").lower()
    players = T.get("players", [])
    if q: players = [p for p in players if q in p.lower()]
    return jsonify(players[:50])

@app.route("/api/tennis/surfaces")
def tennis_surfaces():
    return jsonify(T.get("surfaces", ["Hard","Clay","Grass"]))

@app.route("/api/tennis/predict", methods=["POST"])
def tennis_predict():
    if not T.get("models"): 
        return jsonify({"error":"Tennis model not loaded. Add CSV files to tennis_data/ folder."}), 503
    try:
        data    = request.json
        p1      = data["player1"]
        p2      = data["player2"]
        surface = data.get("surface","Hard")
        best_of = int(data.get("best_of", 3))
        surface_map = {"Hard":0,"Clay":1,"Grass":2,"Carpet":3}
        player_df = T["player_df"]

        # Get the exact feature names the model was trained on
        avail = T["models"].get("avail_features", [])
        if not avail:
            return jsonify({"error":"Model has no stored feature list"}), 500

        def get_feats(player, opponent):
            rows = player_df[player_df["player"]==player].sort_values("date")
            no_data = len(rows)==0
            if no_data:
                r = player_df.iloc[0] if len(player_df)>0 else None
            else:
                r = rows.iloc[-1]
            surf_rows = player_df[(player_df["player"]==player)&(player_df["surface"]==surface)] if not no_data else player_df.iloc[:0]
            h2h = player_df[(player_df["player"]==player)&(player_df["opponent"]==opponent)] if not no_data else player_df.iloc[:0]
            def fv(key, default):
                try:
                    if r is None: return default
                    v = r[key] if key in r.index else default
                    return float(v) if not pd.isna(v) else default
                except: return default
            feats = {
                "career_matches":   fv("career_matches", 0),
                "career_win_rate":  fv("career_win_rate", 0.5),
                "weighted_win_rate":fv("weighted_win_rate", 0.5),
                "surface_win_rate": float(surf_rows["won"].mean()) if len(surf_rows)>0 else fv("surface_win_rate",.5),
                "surface_weighted": float(surf_rows["won"].mean()) if len(surf_rows)>0 else fv("surface_weighted",.5),
                "form_win_rate":    fv("form_win_rate", 0.5),
                "form_trend":       fv("form_trend", 0.0),
                "h2h_win_rate":     float(h2h["won"].mean()) if len(h2h)>0 else 0.5,
                "h2h_matches":      float(len(h2h)),
                "career_aces":      fv("career_aces", 5.0),
                "form_aces":        fv("form_aces", 5.0),
                "career_svp":       fv("career_svp", 60.0),
                "form_svp":         fv("form_svp", 60.0),
                "surface_svp":      float(surf_rows["svp"].dropna().mean()) if len(surf_rows)>0 else fv("surface_svp",60.0),
                "career_bp_save":   fv("career_bp_save", 0.55),
                "form_bp_save":     fv("form_bp_save", 0.55),
                "avg_rank":         fv("avg_rank", 200),
                "rank":             fv("rank", 200),
                "age":              fv("age", 25),
            }
            return no_data, feats

        no_data1, f1 = get_feats(p1, p2)
        no_data2, f2 = get_feats(p2, p1)

        # Build model input using EXACTLY the features the model was trained on
        row = {}
        for k,v in f1.items(): row[f"p1_{k}"] = v
        for k,v in f2.items(): row[f"p2_{k}"] = v
        row["rank_diff"]   = f1.get("rank",200) - f2.get("rank",200)
        row["surface_enc"] = surface_map.get(surface, 0)
        row["best_of"]     = float(best_of)
        # Only use features the model knows about, fill missing with 0
        model_row = {f: row.get(f, 0.0) for f in avail}
        Xp   = pd.DataFrame([model_row])[avail]
        prob = T["models"]["winner"].predict_proba(Xp)[0]
        p1_win = round(float(prob[1])*100, 1)
        p2_win = round(float(prob[0])*100, 1)

        # Confidence
        c1   = abs(prob[1]-.5)*2 * 40
        c2   = min(abs(f1.get("weighted_win_rate",.5)-f2.get("weighted_win_rate",.5))*60, 20)
        c3   = min(abs(f1.get("h2h_win_rate",.5)-.5)*2*40, 15)
        c4   = (0 if no_data1 else 7.5) + (0 if no_data2 else 7.5)
        c5   = min(f1.get("h2h_matches",0)/10, 1.0)*10
        conf = round(min(max(c1+c2+c3+c4+c5+25, 30), 95), 1)

        # Reasons
        reasons = []
        rk1 = int(f1.get("rank",999)); rk2 = int(f2.get("rank",999))
        reasons.append(f"{p1} ranked #{rk1} · {p2} ranked #{rk2}")
        wr1 = round(f1.get("surface_win_rate",.5)*100,1)
        wr2 = round(f2.get("surface_win_rate",.5)*100,1)
        reasons.append(f"On {surface}: {p1} wins {wr1}% · {p2} wins {wr2}%")
        h2h_n = int(f1.get("h2h_matches",0))
        if h2h_n > 0:
            reasons.append(f"H2H: {p1} wins {round(f1.get('h2h_win_rate',.5)*100,1)}% from {h2h_n} meetings")
        else:
            reasons.append("No previous H2H meetings found in dataset")
        fw1 = round(f1.get("form_win_rate",.5)*100,1)
        fw2 = round(f2.get("form_win_rate",.5)*100,1)
        reasons.append(f"Recent form (last 10 matches): {p1} {fw1}% · {p2} {fw2}%")
        reasons.append(f"Serve points won: {p1} {round(f1.get('form_svp',60),1)}% · {p2} {round(f2.get('form_svp',60),1)}%")

        def pcard(player, feats, no_data):
            if no_data: return {"player":player,"no_data":True,"surface":surface}
            ft = feats.get("form_trend",0)
            return {"player":player,"no_data":False,"surface":surface,
                "rank":int(feats.get("rank",999)),
                "career_matches":int(feats.get("career_matches",0)),
                "career_win_rate":round(feats.get("career_win_rate",.5)*100,1),
                "surface_win_rate":round(feats.get("surface_win_rate",.5)*100,1),
                "form_win_rate":round(feats.get("form_win_rate",.5)*100,1),
                "weighted_win_rate":round(feats.get("weighted_win_rate",.5)*100,1),
                "h2h_win_rate":round(feats.get("h2h_win_rate",.5)*100,1),
                "h2h_matches":int(feats.get("h2h_matches",0)),
                "career_aces":round(feats.get("career_aces",0),1),
                "form_aces":round(feats.get("form_aces",0),1),
                "career_svp":round(feats.get("career_svp",0),1),
                "form_svp":round(feats.get("form_svp",0),1),
                "surface_svp":round(feats.get("surface_svp",0),1),
                "bp_save":round(feats.get("form_bp_save",0)*100,1),
                "form_trend":round(float(ft),3),
                "trend_label":"📈 In form" if ft>0.03 else("📉 Losing form" if ft<-0.03 else "➡️ Steady")}

        return jsonify({
            "player1":p1,"player2":p2,"surface":surface,"best_of":best_of,
            "p1_win_pct":p1_win,"p2_win_pct":p2_win,"confidence":conf,
            "reasons":reasons,
            "p1_card":pcard(p1,f1,no_data1),
            "p2_card":pcard(p2,f2,no_data2),
            "model_stats":T.get("stats",{})
        })
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

if __name__ == "__main__":
    initialize()
    app.run(debug=False, port=5000)




