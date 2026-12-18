W, H, FPS = 720, 1280, 30
AUDIO = "vo.mp3"
OUT = "out.mp4"
SCRIPT = [
 "Two islands in the Bering Strait are less than 4 kilometers apart.",                       #0
 "But for most of the day, when it's Monday on one, it's already Tuesday on the other.",     #1
 "These are the Diomede Islands.",                                                           #2
 "Little Diomede belongs to the United States, and Big Diomede to Russia.",                  #3
 "Between them runs the International Date Line,",                                           #4
 "so people call them Yesterday Island and Tomorrow Island.",                                #5
 "You see, in 1728, explorer Vitus Bering sailed through here",                              #6
 "and named them after a saint whose feast day it was.",                                     #7
 "For a long time, the people living on both islands simply crossed the water between them.",#8
 "Then in 1867, America bought Alaska,",                                                     #9
 "and the new border was drawn right between the islands.",                                  #10
 "Then came the Cold War.",                                                                  #11
 "In 1948, the Soviets set up a military base on Big Diomede,",                              #12
 "moved its people to the mainland, and closed the border.",                                 #13
 "This short stretch of water became known as the Ice Curtain.",                             #14
 "Today, Big Diomede has no permanent residents, only soldiers.",                            #15
 "On Little Diomede, about 77 people still live, mostly Iñupiat.",                           #16
 "In the right winter conditions, an ice bridge can even form between the two.",             #17
 "In 1987, swimmer Lynne Cox wanted to break the Ice Curtain.",                              #18
 "She received Soviet permission just one day before.",                                      #19
 "Then she jumped into water barely above freezing, wearing only a swimsuit,",               #20
 "and swam from Alaska toward Russia.",                                                      #21
 "After 2 hours and 16 minutes, she arrived.",                                               #22
 "And on the way, she crossed the date line.",                                               #23
 "A few months later, Gorbachev toasted her at the White House,",                            #24
 "saying it took one brave American just two hours to swim between the two countries.",      #25
 "4 kilometers.",                                                                            #26
 "21 hours.",                                                                                #27
 "One border.",                                                                              #28
]
HIGHLIGHT = ["4","kilometers","monday","tuesday","diomede","russia","yesterday","tomorrow","1728","1867","1948","curtain","77","ice","1987","freezing","21","border"]
BIG, LIT, MID = (-169.047, 65.79), (-168.925, 65.754), (-168.975, 65.772)
US, RU = (40,120,230), (214,36,46)
CAMERA = [
 (0.0, -169.02, 65.78, 9000, -35, 56),
 (1.8, *MID, 2700, 0, 36, "out"),
 ("s:1", *MID, 3200, 8, 42),
 ("s:2", *MID, 2500, 0, 30),
 ("s:3", *MID, 3100, -10, 40),
 ("s:4", *MID, 2500, 0, 45),
 ("s:5", *MID, 2900, 10, 40),
 ("s:6-0.7", *MID, 2900, 6, 40),
 ("s:6", -169.0, 65.6, 45, 0, 35),
 ("s:8", -169.0, 65.7, 70, -8, 40),
 ("s:8+2.2", *MID, 3000, 10, 45),
 ("s:9", *MID, 2800, 0, 40),
 ("s:9+1.6", -160, 64, 14, 0, 38),
 ("s:10+1.4", *MID, 2700, -8, 35),
 ("s:12", *BIG, 4200, 12, 48),
 ("s:14", *MID, 3000, -10, 45),
 ("s:15", *BIG, 4600, 0, 50),
 ("s:16", *LIT, 6000, -15, 50),
 ("s:17", *MID, 3200, 0, 35),
 ("s:18", *MID, 2600, 10, 45),
 ("s:20", *LIT, 4800, -18, 52),
 ("s:22", -169.0, 65.785, 4200, 12, 48),
 ("s:23", *MID, 3600, 0, 40),
 ("s:23+1.0", *MID, 3500, 4, 40),
 ("s:24+0.6", -105, 50, 7, 0, 30),
 ("s:26-0.8", -95, 46, 9, 3, 32),
 ("s:26", *MID, 3000, -12, 42),
 ("se:28", *MID, 2500, 0, 35),
]
MOTION_BLUR = [(0.0, 1.8, 5, 0.0167), (17.0, 17.4, 3, 0.012), (76.6, 77.5, 3, 0.012)]
LAYERS = [
 {"type":"dateline","t0":"w:between","t1":"s:6"},
 {"type":"tint","isle":1,"color":US,"alpha":.6,"t0":"w:united-0.3","t1":"s:6"},
 {"type":"tint","isle":0,"color":RU,"alpha":.6,"t0":"w:russia-0.3","t1":"s:6"},
 {"type":"dateline","color":(255,70,70),"width":10,"t0":"w:border","t1":"s:12"},
 {"type":"tint","isle":0,"color":RU,"alpha":.6,"t0":"s:12","t1":"s:16"},
 {"type":"dateline","color":(150,215,255),"width":14,"t0":"s:13+1.5","t1":"s:15"},
 {"type":"tint","isle":1,"color":US,"alpha":.6,"t0":"s:16","t1":"s:17"},
 {"type":"ice","alpha":.9,"t0":"w:bridge-0.6","t1":"s:18"},
 {"type":"dateline","t0":"w:curtain:1","t1":"s:24"},
 {"type":"dateline","color":(255,70,70),"width":10,"t0":"s:28","t1":1e9},
]
def T(txt, t0, t1, y=0.1, size=110, color="white"):
    return {"type":"bigtext","text":txt,"t0":t0,"t1":t1,"pos":"center" if y is None else (0.06,y),"size":size,"color":color}
def L(at, txt, t0, t1, size=34, off=(0,60)):
    return {"type":"label","at":at,"text":txt,"t0":t0,"t1":t1,"size":size,"offset":off}
def mid(txt,t0,t1,size=80,color="white",y=0.12):
    import PIL.ImageFont as F, os
    f=F.truetype(os.path.join(os.path.dirname(os.path.abspath(__file__)),"fonts/Montserrat.ttf"),size); f.set_variation_by_name("Black")
    return {"type":"bigtext","text":txt,"t0":t0,"t1":t1,"pos":((720-f.getlength(txt))/2/720,y),"size":size,"color":color}
EVENTS = [
 mid("< 4 KM","w:4-0.2","s:1",130,"yellow"),
 T("TUESDAY","w:tuesday","s:2",0.19,70,"yellow"), {"type":"bigtext","text":"MONDAY","t0":"w:monday","t1":"s:2","pos":(0.45,0.11),"size":70},
 mid("DIOMEDE ISLANDS","w:diomede-0.3","s:3",62),
 L(LIT,"Little Diomede · USA","s:3","s:5"), L(BIG,"Big Diomede · RUSSIA","w:big-0.2","s:5",30,(45,-190)),
 mid("DATE LINE","w:date-0.2","s:5",88,"yellow"),
 L(LIT,"YESTERDAY ISLAND","w:yesterday","s:6"), L(BIG,"TOMORROW ISLAND","w:tomorrow","s:6",off=(0,-190)),
 mid("1728","w:1728","s:8",150,"yellow"),
 L((-169,65.75),"Vitus Bering","w:vitus","s:7",40,(0,210)), {"type":"hexicons","t0":"w:sailed-0.2","t1":"s:7","cross":False,"items":[{"kind":"ship","at":(-169,64.6)}]},
 L((-169,65.75),"St. Diomede's Day","w:saint-0.3","s:8",38),
 {"type":"pin","at":BIG,"t0":"w:both-0.2","t1":"s:9"}, {"type":"pin","at":LIT,"t0":"w:islands:1","t1":"s:9"},
 mid("ONE COMMUNITY","w:crossed-0.3","s:9",66),
 mid("1867","w:1867","s:11",150,"yellow"),
 L((-152,64),"ALASKA → USA","w:alaska-0.2","s:10+0.6",40,(0,0)),
 mid("NEW BORDER","w:border-0.4","s:11",74,"white",0.24),
 mid("COLD WAR","w:cold","s:12",105),
 mid("1948","w:1948","s:14",150,"yellow"),
 {"type":"hexicons","t0":"w:military-0.2","t1":"s:13","cross":False,"base_r":80,"items":[{"kind":"warning","at":BIG}]},
 L(BIG,"Residents moved to mainland","w:moved-0.2","s:13+2.0",32,(0,40)),
 mid("BORDER CLOSED","w:closed-0.3","s:14",64,"yellow",0.25),
 mid("ICE CURTAIN","w:curtain-0.5","s:15",90),
 L(BIG,"Soldiers only","w:only-0.3","s:16",40,(0,40)), mid("0 RESIDENTS","w:permanent-0.2","s:16",76),
 {"type":"counter","t0":"w:77-0.2","t1":"s:17","to":77,"prefix":"≈ ","label":"people","y":0.12},
 L(LIT,"Mostly Iñupiat","w:mostly","s:17",40),
 mid("ICE BRIDGE","w:bridge-0.4","s:18",90),
 mid("1987","w:1987","s:19",150,"yellow"), L(MID,"Lynne Cox","w:lynne","s:19",44,(0,110)),
 mid("PERMISSION: 1 DAY BEFORE","w:permission-0.2","s:20",40),
 mid("ALMOST FREEZING","w:freezing-0.5","s:21",62,"yellow"),
 {"type":"pin","at":LIT,"t0":"s:20","t1":"s:22"}, L(LIT,"START · USA","s:21","s:22"), L(BIG,"RUSSIA","w:toward","s:22",44,(0,-110)),
 mid("ABOUT 2 HOURS","w:after:1","s:23",66,"yellow"), {"type":"pin","at":BIG,"t0":"w:arrived-0.2","t1":"s:23"},
 mid("MONDAY → TUESDAY","w:crossed:1","s:24",58),
 L((-77,38.9),"White House","w:white-0.3","s:26",40,(0,30)), {"type":"pin","at":(-77,38.9),"t0":"w:white-0.3","t1":"s:26"},
 {"type":"bubble","at":(-77,38.9),"t0":"w:brave-0.3","t1":"s:26","text":"One brave|American","offset":(-230,-150)},
 mid("4 KM","s:26","s:27",160,"yellow"), mid("21 HOURS","s:27","s:28",120,"yellow"), mid("ONE BORDER","s:28",1e9,88),
]
