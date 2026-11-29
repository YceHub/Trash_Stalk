"""Trash Stalk v3 Raspberry Pi: ONNX dual evidence + spatial duplicate prevention.
Run on Raspberry Pi: python3 trash_stalk_v3_dedup_fixed_rpi.py
"""
import os, csv, time, json
from collections import deque
import onnxruntime as ort
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'trash_stalk_data_confirmed_test'
EVIDENCE = DATA / 'evidence'
CATALOG = DATA / 'catalog'
for p in (DATA, EVIDENCE, CATALOG): p.mkdir(parents=True, exist_ok=True)
CSV_PATH = DATA / 'events.csv'
CATALOG_PATH = DATA / 'catalog.json'
FIELDS = ['id','timestamp','event','object','confidence','review','pixels','image','crop','person_image']
if not CSV_PATH.exists():
    with CSV_PATH.open('w', newline='', encoding='utf-8') as f: csv.writer(f).writerow(FIELDS)

MODEL_PATH = ROOT / 'best.onnx'
PERSON_MODEL_PATH = ROOT / 'yolo11n.onnx'
MODEL_SIZE = 640
PERSON_MODEL_SIZE = 416

# Fallback labels matching the trained 17-class Trash Stalk model.
TRASH_CLASS_NAMES = [
    'Can', 'Cardboard', 'Colored Glass Bottles', 'Face Mask',
    'Glass Bottle', 'Paper Bag', 'Paper Cup', 'Paperboard', 'Peel',
    'Pile of Leaves', 'Plastic Bag', 'Plastic Bottle', 'Plastic Cup',
    'Plastic Wrapper', 'Rags', 'Styrofoam', 'Tetra Pak'
]
YOLO_CONF = 0.25
YOLO_INTERVAL = 0.8  # seconds between model inferences
CAMERA = 0
WIDTH, HEIGHT = 640, 360
DIFF_THRESHOLD = 25
MIN_PIXELS = 85
MIN_AREA = 28
STABLE_SECONDS = 2.2
MOTION_PIXEL_LIMIT = 320
COOLDOWN = 3.0
PERSON_BUFFER_SECONDS = 7.0
CONFIRM_SECONDS = 3.0  # wait for scene to settle after a person moves away
CLEAR_PERSON_SECONDS = 1.2
PERSON_DISTANCE_PIXELS = 110  # proximity tolerance in the 640x360 camera frame
DEDUP_CLEAR_SECONDS = 2.5  # object area must be empty this long before re-arming
DEDUP_BASELINE_THRESHOLD = 18  # grayscale difference from empty baseline


def gray(bgr):
    return cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5,5), 0)


def diff(a,b,threshold=DIFF_THRESHOLD):
    d = cv2.absdiff(a,b)
    _, mask = cv2.threshold(d,threshold,255,cv2.THRESH_BINARY)
    kernel = np.ones((3,3),np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    return cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)


def biggest_box(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask,8)
    valid = [(int(s[4]),tuple(map(int,s[:4]))) for s in stats[1:] if s[4]>=MIN_AREA]
    if not valid: return None
    return max(valid,key=lambda x:x[0])[1]


def signature(img):
    # Lightweight image-example matching, NOT a trained object classifier.
    if img is None or img.size==0: return None
    hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv],[0,1],None,[24,16],[0,180,0,256])
    cv2.normalize(hist,hist)
    return hist


class App:
    def __init__(self,root):
        self.root=root
        root.title('Trash Stalk v3 — Dual Evidence + Duplicate Prevention')
        root.geometry('1250x760')
        root.minsize(900,600)
        root.configure(bg='#0c1722')
        # Raspberry Pi uses V4L2 for USB webcams; fall back to OpenCV default.
        self.cap=cv2.VideoCapture(CAMERA,cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap=cv2.VideoCapture(CAMERA)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS,15)
        self.roi=None; self.empty=None; self.reference=None
        self.last_frame=None; self.prev=None; self.stable_from=None
        self.last_event=0; self.last_motion=0; self.selected_id=None
        self.events=[]; self.photo=None; self.maskphoto=None; self.evidencephoto=None
        self.catalog=self.load_catalog()
        self.model=None
        self.person_model=None
        self.model_input_name=None
        self.person_input_name=None
        self.model_names={i:n for i,n in enumerate(TRASH_CLASS_NAMES)}
        self.person_detections=[]
        self.person_buffer=deque()
        self.pending_change=None
        self.person_clear_since=None
        self.saved_object_regions=[]  # ROI-local regions already logged; re-arm only after removal
        self.confirmed_candidate_at=0.0
        self.detections=[]
        self.last_yolo=0.0
        self.yolo_error=None
        try:
            self.model=ort.InferenceSession(str(MODEL_PATH), providers=['CPUExecutionProvider'])
            self.model_input_name=self.model.get_inputs()[0].name
            self.model_names=self.read_model_names(self.model, self.model_names)
            print('Trash model loaded:', MODEL_PATH.name, flush=True)
        except Exception as exc:
            self.yolo_error=str(exc)
            print('Trash model unavailable:', exc, flush=True)
        try:
            self.person_model=ort.InferenceSession(str(PERSON_MODEL_PATH), providers=['CPUExecutionProvider'])
            self.person_input_name=self.person_model.get_inputs()[0].name
            print('Person model loaded:', PERSON_MODEL_PATH.name, flush=True)
        except Exception as exc:
            print('Person detector unavailable:', exc, flush=True)
        self.build_ui(); self.refresh_history()
        if self.yolo_error:
            self.status.set('YOLO unavailable: '+self.yolo_error[:140])
        else:
            if self.model is not None and self.person_model is not None:
                self.status.set('ONNX models loaded. Select ROI, then capture empty baseline.')
            elif self.model is not None:
                self.status.set('Trash model loaded; person model unavailable.')
            else:
                self.status.set('Trash model unavailable: check best.onnx and dependencies.')
        if not self.cap.isOpened():
            messagebox.showerror('Camera','Could not open webcam index 0.')
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.tick()

    def load_catalog(self):
        try:
            with CATALOG_PATH.open('r',encoding='utf-8') as f: return json.load(f)
        except (FileNotFoundError,json.JSONDecodeError): return []

    def build_ui(self):
        bg='#0c1722'; panel='#172735'; fg='#f0f5fa'
        header=tk.Frame(self.root,bg=bg)
        header.pack(fill='x',padx=12,pady=(8,4))
        tk.Label(header,text='TRASH STALK',font=('Segoe UI',20,'bold'),bg=bg,fg=fg).pack(side='left')
        tk.Label(header,text='  Automatic Monitoring + YOLO  |  v3',font=('Segoe UI',10),bg=bg,fg='#9ab1c7').pack(side='left',padx=8)

        # IMPORTANT: toolbar stays ABOVE the live view, never underneath it.
        toolbar=tk.Frame(self.root,bg=panel)
        toolbar.pack(fill='x',padx=12,pady=(2,4))
        for title,fn in [('Select ROI',self.select_roi),('Capture Empty Baseline',self.baseline),
                         ('Reset Reference',self.reset_reference),('Refresh History',self.refresh_history)]:
            tk.Button(toolbar,text=title,command=fn,padx=7,pady=5).pack(side='left',padx=4,pady=5)
        self.show_mask=tk.BooleanVar(value=True)
        self.show_yolo=tk.BooleanVar(value=True)
        self.show_people=tk.BooleanVar(value=True)
        tk.Checkbutton(toolbar,text='Show person boxes',variable=self.show_people,
                       bg=panel,fg=fg,selectcolor=bg,activebackground=panel,
                       activeforeground=fg).pack(side='right',padx=8)
        tk.Checkbutton(toolbar,text='Show YOLO boxes',variable=self.show_yolo,
                       bg=panel,fg=fg,selectcolor=bg,activebackground=panel,
                       activeforeground=fg).pack(side='right',padx=8)
        tk.Checkbutton(toolbar,text='Show change mask',variable=self.show_mask,
                       command=self.toggle_mask,bg=panel,fg=fg,selectcolor=bg,
                       activebackground=panel,activeforeground=fg).pack(side='right',padx=8)

        self.status=tk.StringVar(value='Select ROI, then capture empty baseline')
        tk.Label(self.root,textvariable=self.status,bg=bg,fg='#ffd47d',
                 anchor='w',font=('Segoe UI',10)).pack(fill='x',padx=16,pady=(0,5))

        main=tk.PanedWindow(self.root,orient=tk.HORIZONTAL,bg=bg,sashwidth=7,
                            sashrelief='flat',bd=0)
        main.pack(fill='both',expand=True,padx=12,pady=(0,5))
        left=tk.Frame(main,bg=panel)
        right=tk.Frame(main,bg=panel,width=350)
        main.add(left,minsize=360,stretch='always')
        main.add(right,minsize=300,stretch='never')
        self.root.after(150,lambda:main.sash_place(0,max(360,main.winfo_width()-355),0))

        tk.Label(left,text='LIVE CAMERA',bg=panel,fg=fg,
                 font=('Segoe UI',11,'bold')).pack(anchor='w',padx=10,pady=(8,2))
        self.video_area=tk.Frame(left,bg='black')
        self.video_area.pack(fill='both',expand=True,padx=10,pady=(0,4))
        self.video_area.pack_propagate(False)
        self.video=tk.Label(self.video_area,bg='black',text='Starting webcam...',fg='white',anchor='center')
        self.video.pack(fill='both',expand=True)
        self.mask_section=tk.Frame(left,bg=panel)
        self.mask_section.pack(fill='x',padx=10,pady=(0,6))
        tk.Label(self.mask_section,text='CHANGE MASK (DIAGNOSTIC)',bg=panel,
                 fg='#b2c6d8',font=('Segoe UI',9)).pack(anchor='w')
        self.mask=tk.Label(self.mask_section,bg='black')
        self.mask.pack(anchor='w')

        tk.Label(right,text='AUTOMATIC EVENT HISTORY',bg=panel,fg=fg,
                 font=('Segoe UI',11,'bold')).pack(anchor='w',padx=10,pady=(9,5))
        history=tk.Frame(right,bg=panel)
        history.pack(fill='both',expand=True,padx=8)
        columns=('id','event','object','review')
        self.tree=ttk.Treeview(history,columns=columns,show='headings',selectmode='browse',height=6)
        for c,sz in [('id',35),('event',100),('object',75),('review',92)]:
            self.tree.heading(c,text=c.upper());self.tree.column(c,width=sz,minwidth=30,anchor='w')
        scroll=ttk.Scrollbar(history,orient='vertical',command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');self.tree.pack(side='left',fill='both',expand=True)
        self.tree.bind('<<TreeviewSelect>>',self.select_event)
        tk.Label(right,text='SELECTED EVENT EVIDENCE',bg=panel,fg=fg,
                 font=('Segoe UI',9,'bold')).pack(anchor='w',padx=10,pady=(7,3))
        self.evidence=tk.Label(right,bg='black',text='Select an event',fg='white')
        self.evidence.pack(fill='x',padx=10)
        self.detail=tk.StringVar(value='Unknown items require review.\nMatches are suggestions.')
        tk.Label(right,textvariable=self.detail,bg=panel,fg='#d0dce8',
                 justify='left',wraplength=315,font=('Segoe UI',9)).pack(anchor='w',padx=10,pady=5)
        actions=tk.Frame(right,bg=panel)
        actions.pack(fill='x',padx=10,pady=(0,7))
        for title,fn in [
            ('Register unknown item',self.register_item),
            ('Confirm: Possible Littering',lambda:self.set_event('POSSIBLE LITTERING')),
            ('Confirm: Object Removed',lambda:self.set_event('OBJECT REMOVED')),
            ('Mark: False Alarm',lambda:self.set_event('FALSE ALARM'))
        ]:
            tk.Button(actions,text=title,command=fn,pady=4).pack(fill='x',pady=2)
        tk.Label(self.root,text=f'Files saved to: {DATA}',bg=bg,fg='#8da7bf',
                 anchor='w',font=('Segoe UI',9)).pack(fill='x',padx=12,pady=(0,4))

    def toggle_mask(self):
        if self.show_mask.get():
            self.mask_section.pack(fill='x',padx=10,pady=(0,6))
        else:
            self.mask_section.pack_forget()

    def select_roi(self):
        if self.last_frame is None: return
        self.status.set('Select floor ROI in popup; press ENTER to accept')
        selected=cv2.selectROI('Select Ground ROI',self.last_frame.copy(),False,False)
        cv2.destroyWindow('Select Ground ROI')
        x,y,w,h=map(int,selected)
        if w>0 and h>0:
            self.roi=(x,y,w,h); self.empty=None; self.reference=None; self.prev=None; self.pending_change=None; self.saved_object_regions=[]
            self.status.set('ROI selected. Clear floor and capture empty baseline.')

    def baseline(self):
        if self.roi is None or self.last_frame is None:
            messagebox.showinfo('ROI','Select the floor ROI first.'); return
        x,y,w,h=self.roi
        self.empty=gray(self.last_frame[y:y+h,x:x+w]); self.reference=self.empty.copy()
        self.prev=self.empty.copy(); self.stable_from=time.monotonic(); self.last_event=time.monotonic()
        self.pending_change=None; self.person_clear_since=None
        self.person_buffer.clear()
        self.saved_object_regions=[]
        self.status.set('Monitoring automatically. Leave floor clear between actions.')

    def reset_reference(self):
        if self.roi is None or self.last_frame is None or self.empty is None: return
        x,y,w,h=self.roi
        self.reference=gray(self.last_frame[y:y+h,x:x+w]); self.prev=self.reference.copy()
        self.stable_from=time.monotonic(); self.last_event=time.monotonic()
        self.pending_change=None; self.person_clear_since=None
        self.status.set('Scene reference reset (original empty baseline preserved).')

    def match_item(self,crop):
        h=signature(crop)
        if h is None: return 'UNKNOWN',0.0
        best_name='UNKNOWN'; best=0.0
        for item in self.catalog:
            img=cv2.imread(str(CATALOG/item['file']))
            ref=signature(img)
            if ref is None: continue
            score=max(0.0,cv2.compareHist(h,ref,cv2.HISTCMP_CORREL))
            if score>best: best=score; best_name=item['name']
        # High threshold intentionally favors review over mistaken certainty.
        if best<0.92: return 'UNKNOWN',round(best,3)
        return best_name,round(best,3)

    @staticmethod
    def read_model_names(session, fallback):
        """Read class labels from ONNX metadata when present."""
        try:
            raw = session.get_modelmeta().custom_metadata_map.get('names')
            if raw:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
                if isinstance(parsed, list):
                    return {i: str(v) for i, v in enumerate(parsed)}
        except Exception as exc:
            print('Could not read ONNX class labels; using fallback labels:', exc, flush=True)
        return fallback

    @staticmethod
    def prepare_onnx_input(frame, input_size):
        """Resize with letterboxing and convert BGR image to normalized RGB NCHW."""
        height, width = frame.shape[:2]
        scale = min(input_size / width, input_size / height)
        new_width = int(round(width * scale))
        new_height = int(round(height * scale))
        resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        pad_x = (input_size - new_width) / 2
        pad_y = (input_size - new_height) / 2
        left = int(round(pad_x - 0.1))
        right = int(round(pad_x + 0.1))
        top = int(round(pad_y - 0.1))
        bottom = int(round(pad_y + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        return tensor, scale, left, top, width, height

    @staticmethod
    def decode_onnx_detections(session, input_name, frame, input_size, confidence, names,
                               only_class=None):
        """Decode end-to-end YOLO output rows: x1,y1,x2,y2,score,class_id."""
        tensor, scale, pad_x, pad_y, frame_w, frame_h = App.prepare_onnx_input(frame, input_size)
        outputs = session.run(None, {input_name: tensor})
        if not outputs:
            return []
        rows = np.asarray(outputs[0])
        if rows.ndim == 3:
            rows = rows[0]
        if rows.ndim != 2 or rows.shape[1] < 6:
            raise ValueError(f'Unexpected ONNX output shape: {np.asarray(outputs[0]).shape}')
        found = []
        for row in rows:
            x1, y1, x2, y2, score, class_value = map(float, row[:6])
            if not np.isfinite([x1, y1, x2, y2, score, class_value]).all():
                continue
            class_id = int(round(class_value))
            if score < confidence or (only_class is not None and class_id != only_class):
                continue
            # ONNX output coordinates are in letterboxed input-image pixels.
            x1 = int(round((x1 - pad_x) / scale))
            y1 = int(round((y1 - pad_y) / scale))
            x2 = int(round((x2 - pad_x) / scale))
            y2 = int(round((y2 - pad_y) / scale))
            x1 = max(0, min(frame_w - 1, x1))
            y1 = max(0, min(frame_h - 1, y1))
            x2 = max(0, min(frame_w, x2))
            y2 = max(0, min(frame_h, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            if only_class is None:
                name = names.get(class_id, f'class_{class_id}')
                found.append((x1, y1, x2, y2, name, float(score)))
            else:
                found.append((x1, y1, x2, y2))
        return found

    def detect_yolo(self, frame):
        """Return trash detections in full-frame pixel coordinates."""
        if self.model is None:
            return []
        try:
            return self.decode_onnx_detections(
                self.model, self.model_input_name, frame, MODEL_SIZE,
                YOLO_CONF, self.model_names)
        except Exception as exc:
            self.yolo_error=str(exc)
            self.status.set('Trash ONNX inference failed: '+self.yolo_error[:110])
            print('Trash detection error:', exc, flush=True)
            return []

    def detect_people(self, frame):
        if self.person_model is None:
            return []
        try:
            return self.decode_onnx_detections(
                self.person_model, self.person_input_name, frame, PERSON_MODEL_SIZE,
                0.35, {0: 'person'}, only_class=0)
        except Exception as exc:
            print('Person detection error:', exc, flush=True)
            return []

    def buffer_people(self, frame, now):
        # Frames are RAM-only until a qualifying possible-littering event.
        while self.person_buffer and now-self.person_buffer[0][0]>PERSON_BUFFER_SECONDS:
            self.person_buffer.popleft()
        if self.person_detections:
            self.person_buffer.append((now,frame.copy(),list(self.person_detections)))

    def nearby_person_frame(self, changed_box, before_time=None):
        """Return closest buffered person near the event; association is NOT proof."""
        x,y,w,h=self.roi
        bx,by,bw,bh=changed_box
        cx=x+bx+bw/2; cy=y+by+bh/2
        now=time.monotonic()
        candidates=[]
        for stamp,frame,people in self.person_buffer:
            if now-stamp>PERSON_BUFFER_SECONDS: continue
            if before_time is not None and stamp>before_time: continue
            for x1,y1,x2,y2 in people:
                dx=max(x1-cx,0,cx-x2)
                dy=max(y1-cy,0,cy-y2)
                distance=(dx*dx+dy*dy)**0.5
                if distance<=PERSON_DISTANCE_PIXELS:
                    candidates.append((distance+(now-stamp)*2,frame,(x1,y1,x2,y2)))
        if not candidates: return None
        _,frame,person_box=min(candidates,key=lambda item:item[0])
        return frame,person_box

    def person_over_roi(self):
        if self.roi is None:return False
        x,y,w,h=self.roi
        for a,b,c,d in self.person_detections:
            if max(x,a)<min(x+w,c) and max(y,b)<min(y+h,d):
                return True
        return False

    def update_saved_regions(self, current, now):
        """Re-arm a logged location only after its object is physically removed.

        Regions use the ORIGINAL empty baseline, not the evolving reference.
        This avoids duplicate evidence from illumination flicker and minor motion.
        """
        if self.empty is None:
            return
        remaining=[]
        for item in self.saved_object_regions:
            x,y,w,h=item['box']
            patch=current[y:y+h,x:x+w]
            base=self.empty[y:y+h,x:x+w]
            if patch.size == 0:
                continue
            changed_fraction=float(np.mean(cv2.absdiff(patch,base)>DEDUP_BASELINE_THRESHOLD))
            # Require nearly all of the recorded object region to look empty.
            if changed_fraction < 0.06:
                if item['clear_since'] is None:
                    item['clear_since']=now
                if now-item['clear_since']>=DEDUP_CLEAR_SECONDS:
                    continue
            else:
                item['clear_since']=None
            remaining.append(item)
        self.saved_object_regions=remaining

    def already_logged_here(self, box):
        bx,by,bw,bh=box
        for item in self.saved_object_regions:
            x,y,w,h=item['box']
            ix=max(0,min(bx+bw,x+w)-max(bx,x))
            iy=max(0,min(by+bh,y+h)-max(by,y))
            overlap=ix*iy
            if overlap and overlap/min(bw*bh,w*h)>=0.30:
                return True
        return False

    def check_pending_event(self, frame, current, now):
        """Only commit after an unobstructed, stable scene and a matching trash box."""
        if self.pending_change is None:return
        pending=self.pending_change
        if self.person_over_roi():
            self.person_clear_since=None
            return
        if self.person_clear_since is None:
            self.person_clear_since=now
            return
        if now-self.person_clear_since<CLEAR_PERSON_SECONDS:return
        if now-pending['started']<CONFIRM_SECONDS:return
        if now-self.last_motion<STABLE_SECONDS:return
        x,y,w,h=self.roi
        change=diff(self.reference,current)
        box=biggest_box(change)
        if box is None or cv2.countNonZero(change)<MIN_PIXELS:
            self.pending_change=None
            self.status.set('Change did not persist after person left; no evidence saved.')
            return
        # Compare to original empty baseline to distinguish additions from removals.
        before=np.abs(self.reference.astype(np.float32)-self.empty.astype(np.float32))
        after=np.abs(current.astype(np.float32)-self.empty.astype(np.float32))
        region=change>0
        delta=float(after[region].mean()-before[region].mean()) if np.any(region) else 0
        if delta<=9:
            self.pending_change=None
            self.status.set(f'No confirmed addition (baseline delta {delta:.1f}); no person photo saved.')
            return
        if self.already_logged_here(box):
            self.pending_change=None
            self.status.set('Duplicate suppressed: this object location is already logged.')
            return
        name,score,source=self.classify_event(frame,box)
        # Object category is optional for suspected-event evidence. A persistent
        # localized addition can be saved as UNKNOWN for manual review.
        # This is NOT proof that the nearby person discarded the object.
        if source!='YOLO':
            name,score='UNKNOWN',0.0
        person=self.nearby_person_frame(box,before_time=pending['last_person_time'])
        if person is None:
            self.pending_change=None
            self.status.set('Persistent change found, but no nearby person frame; no photo saved.')
            return
        self.record(frame,change,box,cv2.countNonZero(change),
                    person_match=person,confirmed_name=name,confirmed_score=score)
        self.saved_object_regions.append({'box':box,'clear_since':None})
        self.reference=current.copy()
        self.last_event=now
        self.stable_from=now
        self.pending_change=None
        self.person_clear_since=None

    def classify_event(self, frame, box):
        """Match detections to the change region, without guessing unknown classes."""
        x,y,w,h=self.roi
        bx,by,bw,bh=box
        rx1,ry1,rx2,ry2=x+bx,y+by,x+bx+bw,y+by+bh
        candidates=[]
        # Fresh inference on the event frame avoids using stale YOLO results.
        detections=self.detect_yolo(frame) if self.model is not None else []
        self.detections=detections
        for x1,y1,x2,y2,name,score in detections:
            overlap=max(0,min(rx2,x2)-max(rx1,x1))*max(0,min(ry2,y2)-max(ry1,y1))
            det_area=max(1,(x2-x1)*(y2-y1))
            if overlap/det_area >= 0.15:
                candidates.append((score,name))
        if candidates:
            score, name = max(candidates)
            score = round(score, 3)
            if score < 0.40:
                return 'UNKNOWN', score, 'LOW CONFIDENCE'
            if score < 0.70:
                return f'Possible {name}', score, 'YOLO'
            return name, score, 'YOLO'
        return 'UNKNOWN', 0.0, 'NONE'

    def record(self,frame,mask,box,pixels,person_match=None,confirmed_name=None,confirmed_score=0.0):
        x,y,w,h=self.roi; bx,by,bw,bh=box
        pad=7; x1=max(0,bx-pad); y1=max(0,by-pad)
        x2=min(w,bx+bw+pad); y2=min(h,by+bh+pad)
        crop=frame[y+y1:y+y2,x+x1:x+x2].copy()
        name,confidence,source=(confirmed_name,confirmed_score,'YOLO') if confirmed_name else self.classify_event(frame,box)
        if name=='UNKNOWN' and self.catalog:
            # Example matching is only a suggestion, not YOLO recognition.
            suggested,sim=self.match_item(crop)
            if suggested!='UNKNOWN':
                name=suggested+' (example match)'
                confidence=sim
                source='EXAMPLE'
        # Compare scene with empty baseline for a tentative direction only.
        before=np.abs(self.reference.astype(np.float32)-self.empty.astype(np.float32))
        after=gray(frame[y:y+h,x:x+w])
        after=np.abs(after.astype(np.float32)-self.empty.astype(np.float32))
        region=mask>0
        delta=float(after[region].mean()-before[region].mean()) if np.any(region) else 0
        event='SUSPECTED LITTERING' if person_match is not None else ('POSSIBLE LITTERING' if delta>9 else ('OBJECT REMOVED' if delta< -9 else 'UNCLASSIFIED CHANGE'))
        review='REVIEW NEEDED'
        # Person frame was selected only after a confirmed, settled scene.
        event_id=(max((int(e['id']) for e in self.events),default=0)+1)
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        image_path=EVIDENCE/f'{stamp}_evidence.jpg'; crop_path=EVIDENCE/f'{stamp}_crop.jpg'
        person_path=EVIDENCE/f'{stamp}_person.jpg' if person_match else None
        annotated=frame.copy()
        cv2.rectangle(annotated,(x+x1,y+y1),(x+x2,y+y2),(0,255,0),2)
        cv2.putText(annotated,f'{event}: {name}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,255),2)
        if not cv2.imwrite(str(image_path),annotated) or not cv2.imwrite(str(crop_path),crop):
            self.status.set('ERROR: Could not save evidence'); return
        if person_match:
            person_frame,person_box=person_match
            x1p,y1p,x2p,y2p=person_box
            person_annotated=person_frame.copy()
            cv2.rectangle(person_annotated,(x1p,y1p),(x2p,y2p),(255,180,0),2)
            cv2.putText(person_annotated,'PERSON NEAR SUSPECTED EVENT - REVIEW',
                        (8,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,255),2)
            if not cv2.imwrite(str(person_path),person_annotated):
                person_path=None
        row=dict(id=str(event_id),timestamp=datetime.now().isoformat(timespec='seconds'),event=event,
                 object=name,confidence=str(confidence),review=review,pixels=str(pixels),image=str(image_path),crop=str(crop_path),
                 person_image=str(person_path) if person_path else '')
        self.events.append(row); self.write_events(); self.populate_history()
        print(f"EVENT #{event_id} | {event} | {name} | {review} | {pixels} pixels",flush=True)
        self.status.set(f'Event #{event_id} saved — suspected event, {name}; review both images')

    def write_events(self):
        with CSV_PATH.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore')
            writer.writeheader(); writer.writerows(self.events)

    def refresh_history(self):
        with CSV_PATH.open('r',newline='',encoding='utf-8') as f:
            self.events=list(csv.DictReader(f))
        self.populate_history()

    def populate_history(self):
        for item in self.tree.get_children(): self.tree.delete(item)
        for row in reversed(self.events):
            self.tree.insert('', 'end',iid=row['id'],values=(row['id'],row['event'],row['object'],row['review']))

    def select_event(self,_=None):
        selection=self.tree.selection()
        if not selection:return
        self.selected_id=selection[0]
        row=next((r for r in self.events if r['id']==self.selected_id),None)
        if not row:return
        self.detail.set(f"Time: {row['timestamp']}\nEvent: {row['event']}\nObject: {row['object']}\nReview: {row['review']}\nMatch score: {row['confidence']}\nPerson evidence: {row.get('person_image') or 'Not captured'}")
        img=cv2.imread(row.get('person_image') or row['image'])
        if img is not None:
            img=cv2.cvtColor(cv2.resize(img,(300,135)),cv2.COLOR_BGR2RGB)
            self.evidencephoto=ImageTk.PhotoImage(Image.fromarray(img))
            self.evidence.configure(image=self.evidencephoto,text='',height=135)

    def register_item(self):
        row=next((r for r in self.events if r['id']==self.selected_id),None)
        if not row:
            messagebox.showinfo('Select event','Select an event first.'); return
        name=simpledialog.askstring('Register item','Object name (e.g. Bottle, Comb):',parent=self.root)
        if not name or not name.strip():return
        name=name.strip()[:60]
        img=cv2.imread(row['crop'])
        if img is None:
            messagebox.showerror('Missing image','Crop image was not found.'); return
        filename=f'item_{int(time.time()*1000)}.jpg'
        if not cv2.imwrite(str(CATALOG/filename),img):return
        self.catalog.append({'name':name,'file':filename})
        with CATALOG_PATH.open('w',encoding='utf-8') as f:json.dump(self.catalog,f,indent=2)
        row['object']=name;row['review']='MANUALLY REGISTERED';self.write_events();self.populate_history()
        self.status.set(f'{name} registered. Future similar crops can be suggested automatically.')

    def set_event(self,label):
        row=next((r for r in self.events if r['id']==self.selected_id),None)
        if not row:
            messagebox.showinfo('Select event','Select an event first.');return
        row['event']=label;row['review']='MANUALLY VERIFIED'
        self.write_events();self.populate_history();self.status.set(f'Event #{row["id"]} verified: {label}')

    def tick(self):
        if not self.cap.isOpened():return
        ok,frame=self.cap.read()
        if ok:
            self.last_frame=frame.copy(); display=frame.copy()
            now_yolo=time.monotonic()
            if (self.model is not None or self.person_model is not None) and now_yolo-self.last_yolo>=YOLO_INTERVAL:
                self.detections=self.detect_yolo(frame) if self.model is not None else []
                self.person_detections=self.detect_people(frame) if self.person_model is not None else []
                self.last_yolo=now_yolo
            self.buffer_people(frame,time.monotonic())
            if self.show_people.get():
                for x1,y1,x2,y2 in self.person_detections:
                    cv2.rectangle(display,(x1,y1),(x2,y2),(255,170,0),2)
                    cv2.putText(display,'PERSON (not an event)',(x1,max(15,y1-7)),
                                cv2.FONT_HERSHEY_SIMPLEX,.43,(255,170,0),1)
            if self.show_yolo.get():
                for x1,y1,x2,y2,name,score in self.detections:
                    cv2.rectangle(display,(x1,y1),(x2,y2),(0,255,0),2)
                    caption=f'{name} {score:.0%}'
                    cv2.putText(display,caption,(x1,max(15,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,255,0),2)
            mask=np.zeros(frame.shape[:2],np.uint8)
            if self.roi:
                x,y,w,h=self.roi
                cv2.rectangle(display,(x,y),(x+w,y+h),(0,220,255),2)
                if self.reference is not None:
                    current=gray(frame[y:y+h,x:x+w]); self.update_saved_regions(current,time.monotonic()); change=diff(self.reference,current)
                    mask[y:y+h,x:x+w]=change
                    now=time.monotonic()
                    if self.prev is None:self.prev=current.copy();self.stable_from=now
                    motion=diff(self.prev,current,18)
                    motion_pixels=cv2.countNonZero(motion)
                    # Tolerate small pixel fluctuations, reset only on substantial motion.
                    if motion_pixels>MOTION_PIXEL_LIMIT:self.stable_from=now;self.last_motion=now
                    self.prev=current.copy()
                    changed=cv2.countNonZero(change)
                    elapsed=now-(self.stable_from or now)
                    # Start a pending candidate, but do NOT save images while a person
                    # is moving in the ROI or while the change is unverified.
                    if changed>=MIN_PIXELS and now-self.last_event>COOLDOWN:
                        if self.pending_change is None:
                            self.pending_change={'started':now,'last_person_time':now}
                        if self.person_over_roi():
                            self.pending_change['last_person_time']=now
                        self.check_pending_event(frame,current,now)
                    else:
                        if self.pending_change is not None and changed<MIN_PIXELS:
                            self.pending_change=None
                            self.person_clear_since=None
                        if changed<MIN_PIXELS and elapsed>=STABLE_SECONDS:
                            self.status.set('Monitoring — no confirmed littering event')
            # Fit video inside available area WITHOUT pushing buttons off-screen.
            # Use the actual display label dimensions. On first render, Tk may
            # report 1x1; fall back to a useful 640x360 preview.
            available_w=self.video.winfo_width()
            available_h=self.video.winfo_height()
            if available_w < 100 or available_h < 80:
                available_w, available_h = 640, 360
            scale=min(available_w/frame.shape[1],available_h/frame.shape[0])
            target_width=max(1,int(frame.shape[1]*scale))
            target_height=max(1,int(frame.shape[0]*scale))
            rgb=cv2.cvtColor(cv2.resize(display,(target_width,target_height)),cv2.COLOR_BGR2RGB)
            self.photo=ImageTk.PhotoImage(Image.fromarray(rgb))
            self.video.configure(image=self.photo,text="",width=0,height=0)
            if self.show_mask.get():
                preview=cv2.resize(mask,(240,135))
                self.maskphoto=ImageTk.PhotoImage(Image.fromarray(preview))
                self.mask.configure(image=self.maskphoto)
        else:
            self.status.set("Camera opened, but no frame received. Close other camera apps and restart.")
        self.root.after(70,self.tick)

    def close(self):
        if self.cap:self.cap.release()
        cv2.destroyAllWindows();self.root.destroy()


if __name__=='__main__':
    root=tk.Tk();App(root);root.mainloop()
