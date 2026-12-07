"""Create a reader-facing PDF for the M09 BRN byte-memory result."""
from pathlib import Path
import json
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph,
                                Spacer, PageBreak, NextPageTemplate, Table,
                                TableStyle, Flowable, KeepTogether)

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'results/raw/M09-BRN-BYTE-LM-V01_20261207_114116.json'
OUT=ROOT/'output/pdf/BRN_Confidence_Routed_Memory_Research_Brief.pdf'
data=json.loads(RAW.read_text(encoding='utf-8'))
S=data['summary']

INK=colors.HexColor('#142238'); NAVY=colors.HexColor('#101B30')
TEAL=colors.HexColor('#25B9B1'); PALE=colors.HexColor('#F2F5F8')
MUTED=colors.HexColor('#5D6A7C'); LINE=colors.HexColor('#D7DEE7')
WHITE=colors.white

styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='CoverKicker',fontName='Helvetica-Bold',fontSize=9,leading=12,textColor=TEAL,spaceAfter=16))
styles.add(ParagraphStyle(name='CoverTitle',fontName='Helvetica-Bold',fontSize=31,leading=35,textColor=WHITE,spaceAfter=18))
styles.add(ParagraphStyle(name='CoverDeck',fontName='Helvetica',fontSize=13,leading=19,textColor=colors.HexColor('#D5DFEA'),spaceAfter=12))
styles.add(ParagraphStyle(name='CoverMeta',fontName='Helvetica',fontSize=9,leading=13,textColor=colors.HexColor('#AAB8C9')))
styles.add(ParagraphStyle(name='Section',fontName='Helvetica-Bold',fontSize=21,leading=25,textColor=INK,spaceAfter=10,keepWithNext=True))
styles.add(ParagraphStyle(name='Subsection',fontName='Helvetica-Bold',fontSize=12,leading=16,textColor=INK,spaceBefore=8,spaceAfter=5,keepWithNext=True))
styles.add(ParagraphStyle(name='Body2',fontName='Helvetica',fontSize=9.4,leading=14,textColor=INK,spaceAfter=7))
styles.add(ParagraphStyle(name='Small',fontName='Helvetica',fontSize=7.6,leading=10.5,textColor=MUTED,spaceAfter=4))
styles.add(ParagraphStyle(name='Callout',fontName='Helvetica-Bold',fontSize=12,leading=17,textColor=INK))
styles.add(ParagraphStyle(name='TableHead',fontName='Helvetica-Bold',fontSize=7.6,leading=9.5,textColor=WHITE))
styles.add(ParagraphStyle(name='TableCell',fontName='Helvetica',fontSize=8,leading=10,textColor=INK))
styles.add(ParagraphStyle(name='TableStrong',fontName='Helvetica-Bold',fontSize=8,leading=10,textColor=INK))

def P(text,style='Body2'):return Paragraph(text,styles[style])

class MechanismDiagram(Flowable):
    def __init__(self):super().__init__();self.width=7*inch;self.height=1.55*inch
    def draw(self):
        c=self.canv; boxes=[('Text facts','"Maya likes tea"'),('Learned parser','person / relation / value'),('BRN memory','candidate values + confidence'),('Byte decoder','score answer bytes')]
        gap=14;bw=(self.width-3*gap)/4;y=24;bh=66
        for i,(title,sub) in enumerate(boxes):
            x=i*(bw+gap);fill=[colors.HexColor('#EAF4F6'),colors.HexColor('#EDF0FB'),colors.HexColor('#F0EDFB'),colors.HexColor('#F8F1E9')][i]
            c.setFillColor(fill);c.setStrokeColor(LINE);c.roundRect(x,y,bw,bh,8,fill=1,stroke=1)
            c.setFillColor(INK);c.setFont('Helvetica-Bold',8.1);c.drawCentredString(x+bw/2,y+42,title)
            c.setFillColor(MUTED);c.setFont('Helvetica',6.8);c.drawCentredString(x+bw/2,y+24,sub)
            if i<3:
                c.setStrokeColor(TEAL);c.setLineWidth(1.6);c.line(x+bw+2,y+bh/2,x+bw+gap-3,y+bh/2)
                c.line(x+bw+gap-6,y+bh/2+3,x+bw+gap-3,y+bh/2);c.line(x+bw+gap-6,y+bh/2-3,x+bw+gap-3,y+bh/2)
        c.setFillColor(MUTED);c.setFont('Helvetica-Oblique',7);c.drawCentredString(self.width/2,6,'Only parser predictions enter memory; gold labels are used for scoring.')

class ResultChart(Flowable):
    def __init__(self):super().__init__();self.width=7*inch;self.height=2.55*inch
    def draw(self):
        c=self.canv;left=142;right=self.width-15;top=self.height-15;bottom=30;plotw=right-left;ploth=top-bottom;xmax=.4
        for x in [0,.1,.2,.3,.4]:
            xx=left+x/xmax*plotw;c.setStrokeColor(LINE);c.setLineWidth(.45);c.line(xx,bottom,xx,top)
            c.setFillColor(MUTED);c.setFont('Helvetica',7);c.drawCentredString(xx,bottom-12,f'{x*100:.0f}%')
        labels=[('Confidence BRN',S['brn_confidence']['exact_answer_accuracy'],'#6555B4'),('BRN global-copy',S['brn_global']['exact_answer_accuracy'],'#247F92'),('Last-write',S['last_write']['exact_answer_accuracy'],'#C4773F'),('No memory',S['direct']['exact_answer_accuracy'],'#65768A')]
        rowh=ploth/4
        for i,(label,stat,hexcol) in enumerate(labels):
            y=top-(i+.5)*rowh;mean=stat['mean'];sd=stat['sd'];xend=left+mean/xmax*plotw
            c.setFillColor(INK);c.setFont('Helvetica-Bold' if i==0 else 'Helvetica',8);c.drawRightString(left-10,y-2,label)
            c.setFillColor(colors.HexColor(hexcol));c.roundRect(left,y-5,max(2,xend-left),10,3,fill=1,stroke=0)
            lo=max(0,mean-sd);hi=min(xmax,mean+sd);xlo=left+lo/xmax*plotw;xhi=left+hi/xmax*plotw
            c.setStrokeColor(INK);c.setLineWidth(.9);c.line(xlo,y,xhi,y);c.line(xlo,y-3,xlo,y+3);c.line(xhi,y-3,xhi,y+3)
            c.setFillColor(INK);c.setFont('Helvetica-Bold',7.4);c.drawString(xend+5,y-2,f'{mean*100:.1f}%')
        c.setFillColor(MUTED);c.setFont('Helvetica',7);c.drawString(left,bottom-25,'Exact answer selection among 48 candidate value strings. Bars show mean; whiskers show sample SD.')

def base_table_style():
    return TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,-1),(-1,-1),.5,LINE),('BACKGROUND',(0,0),(-1,0),INK)])

def page_cover(canvas,doc):
    canvas.saveState();w,h=letter;canvas.setFillColor(NAVY);canvas.rect(0,0,w,h,fill=1,stroke=0)
    canvas.setFillColor(colors.HexColor('#1B2942'));canvas.circle(w-28,h-30,170,fill=1,stroke=0)
    canvas.setFillColor(colors.HexColor('#152741'));canvas.circle(w-8,h-30,105,fill=1,stroke=0)
    canvas.setStrokeColor(colors.HexColor('#2E405C'));canvas.setLineWidth(.45)
    for x in range(35,int(w),46):canvas.line(x,35,x,h-35)
    for y in range(40,int(h),46):canvas.line(35,y,w-35,y)
    canvas.restoreState()

def page_body(canvas,doc):
    canvas.saveState();w,h=letter
    canvas.setFillColor(INK);canvas.rect(0,h-31,w,31,fill=1,stroke=0);canvas.setFillColor(TEAL);canvas.rect(0,h-31,5,31,fill=1,stroke=0)
    canvas.setFillColor(WHITE);canvas.setFont('Helvetica-Bold',7.5);canvas.drawString(47,h-20,'NEURON RESEARCH LAB')
    canvas.setFillColor(colors.HexColor('#BCC8D8'));canvas.setFont('Helvetica',7);canvas.drawRightString(w-44,h-20,'RESEARCH BRIEF / M09-BRN-BYTE-LM-V01')
    canvas.setStrokeColor(LINE);canvas.setLineWidth(.6);canvas.line(45,36,w-45,36)
    canvas.setFillColor(MUTED);canvas.setFont('Helvetica',7);canvas.drawString(45,23,'BRN CONFIDENCE ROUTING  |  DECEMBER 2026');canvas.drawRightString(w-45,23,str(doc.page))
    canvas.restoreState()

class BriefDoc(BaseDocTemplate):
    def __init__(self,path):
        super().__init__(str(path),pagesize=letter,title='A Confidence-Aware Memory Route Helps a Byte Decoder Answer Facts',author='Neuron Research Lab',subject='Five-seed BRN byte-memory experiment')
        cover=Frame(.68*inch,.63*inch,7.14*inch,9.55*inch,id='cover',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        body=Frame(.66*inch,.62*inch,7.18*inch,9.45*inch,id='body',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        self.addPageTemplates([PageTemplate(id='cover',frames=cover,onPage=page_cover),PageTemplate(id='body',frames=body,onPage=page_body)])

story=[]
story += [Spacer(1,.52*inch),P('NEURON RESEARCH LAB  /  EXPERIMENTAL SYSTEMS','CoverKicker'),
          P('A memory route helps a byte decoder answer facts','CoverTitle'),
          P('A plain-language report on a five-seed experiment with Bayesian Relational Neuron (BRN) memory.','CoverDeck'),Spacer(1,.22*inch)]
coverbox=Table([[P('<font color="#142238"><b>THE RESULT</b></font><br/><font color="#6555B4"><b>30.83%</b></font> exact answer selection with confidence-routed BRN, compared with <b>4.28%</b> for BRN global-copy and <b>4.33%</b> for last-write memory.','Callout')],
                [P('The confidence route beat both memory controls on all five paired seeds. The preregistered gate passed for this controlled fact-answer task.','Body2')]],colWidths=[6.2*inch])
coverbox.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#F4F6FA')),('LEFTPADDING',(0,0),(-1,-1),15),('RIGHTPADDING',(0,0),(-1,-1),15),('TOPPADDING',(0,0),(-1,-1),12),('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBEFORE',(0,0),(0,-1),4,TEAL)]))
story += [coverbox,Spacer(1,.34*inch),P('WHAT THIS MEANS','CoverKicker'),P('A small, explicit memory can give a byte-level decoder a useful fact to answer with - when the decoder also learns how strongly to trust the memory read.','CoverDeck'),Spacer(1,1.55*inch),P('Experiment M09-BRN-BYTE-LM-V01  |  December 7, 2026','CoverMeta'),P('This is a research result about controlled relational question answering. It is not a claim that BRN is a complete language model or a replacement for Transformers.','CoverMeta'),NextPageTemplate('body'),PageBreak()]

story += [P('The question we tested','Section'),P('A language model may read a fact early in a text and need it later, after many unrelated words. We tested whether a compact relational memory could hold onto facts and help a byte decoder select an answer when asked. A byte decoder reads text as a sequence of small encoded units, rather than whole words.','Body2'),P('<b>Example.</b> A text says, "At the cafe, Maya\'s favorite drink is tea." Later it asks, "What is Maya\'s favorite drink at the cafe?" The model must connect the person, relation, place, and value.','Body2'),MechanismDiagram(),P('How the memory route works','Subsection'),P('1. A trained text parser turns each statement into a predicted record: (context, person, relation, value). It also reports how confident it is.','Body2'),P('2. BRN keeps a small probability-based memory for each relation key. Its read returns a likely value and a confidence score.','Body2'),P('3. The byte decoder scores possible answer characters. A learned gate adds a boost to characters that match the retrieved value. The boost grows or shrinks with BRN confidence.','Body2')]
call=Table([[P('In everyday terms','Subsection'),P('BRN gives the decoder both a recalled answer and a clue about how sure that recall is. The decoder learns whether to use that clue strongly or cautiously.','Body2')]],colWidths=[1.45*inch,5.3*inch])
call.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),PALE),('BOX',(0,0),(-1,-1),.5,LINE),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
story += [Spacer(1,7),call,Spacer(1,6),P('This is an algorithmic memory component, not a biological neuron model. The experiment tests how the memory connects to a decoder, rather than replacing the decoder itself.','Small'),PageBreak()]

story += [P('How the experiment was run','Section'),P('All four conditions used the same causal byte GRU, the same learned parser, the same generated fact streams, and paired random seeds. Only the memory and answer-routing path changed.','Body2')]
rows=[[P('Condition','TableHead'),P('What it does','TableHead')],[P('No memory','TableStrong'),P('Decoder answers from its learned weights and the question text alone.','TableCell')],[P('Last-write','TableStrong'),P('Stores the latest observed value for each relation key and uses a learned global answer boost.','TableCell')],[P('BRN global-copy','TableStrong'),P('Uses BRN probability memory, but applies one global boost to its retrieved value.','TableCell')],[P('BRN confidence','TableStrong'),P('Uses the same BRN read, with an answer boost that depends on its confidence.','TableCell')]]
t=Table(rows,colWidths=[1.45*inch,5.3*inch],repeatRows=1);t.setStyle(base_table_style());story += [t,Spacer(1,10),P('Data and training','Subsection')]
design=[('Five paired seeds','All four conditions were run with the same seed-specific examples, decoder initialization, and update schedule.'),('Fact stream','Each episode included 720 observations across 144 relation keys, revisions, and observation noise that increased from 15% to 40%.'),('Parser','A bidirectional GRU was trained on 20,000 controlled fact and question utterances per seed for 10 epochs. Only its predictions were sent to memory.'),('Byte learning','Each of 250 training rounds used one fact-answer batch and one Tiny Shakespeare next-byte batch.'),('Evaluation','Each seed had 864 held-out questions. The decoder ranked all 48 possible value strings by average byte log-likelihood; the top-ranked string was the selected answer.')]
for h,b in design:story.append(KeepTogether([P(h,'Subsection'),P(b,'Body2')]))
story += [P('Two outcomes are kept separate: answer selection measures fact recall in a controlled task; Shakespeare byte perplexity measures ordinary prose prediction.','Small'),PageBreak()]

story += [P('What happened','Section'),P('The confidence-aware route changed how effectively the decoder used memory. Its answer-selection accuracy was about seven times the BRN global-copy score and about seven times the last-write score. It beat BRN global-copy on every seed. With 48 answer choices, random selection is about 2.08%; no-memory scored 2.20%.','Body2'),ResultChart(),Spacer(1,3)]
metric_rows=[[P('Condition','TableHead'),P('Exact answer','TableHead'),P('Answer byte accuracy','TableHead'),P('Answer byte NLL','TableHead'),P('Prose byte PPL','TableHead')]]
for key,label in [('brn_confidence','Confidence BRN'),('brn_global','BRN global-copy'),('last_write','Last-write'),('direct','No memory')]:
    s=S[key];metric_rows.append([P(label,'TableStrong'),P(f"{s['exact_answer_accuracy']['mean']*100:.2f}% +/- {s['exact_answer_accuracy']['sd']*100:.2f}",'TableCell'),P(f"{s['answer_byte_accuracy']['mean']*100:.1f}%",'TableCell'),P(f"{s['answer_byte_nll']['mean']:.3f}",'TableCell'),P(f"{s['shakespeare_perplexity']['mean']:.2f} +/- {s['shakespeare_perplexity']['sd']:.2f}",'TableCell')])
mt=Table(metric_rows,colWidths=[1.35*inch,1.15*inch,1.15*inch,1.08*inch,1.65*inch],repeatRows=1);mt.setStyle(base_table_style());story += [mt,Spacer(1,5),P('Answer byte accuracy is the share of answer bytes predicted correctly. NLL is the penalty for assigning low probability to the correct byte; lower is better. Prose perplexity (PPL) summarizes uncertainty in Tiny Shakespeare next-byte prediction; lower is better.','Small'),P('<b>Paired gain:</b> +26.55 percentage points over BRN global-copy and +26.50 points over last-write; both gains were positive on 5 of 5 seeds. The parser got 99.96% of held-out relation fields correct.','Body2'),P('Reading the prose score','Subsection'),P('Confidence BRN reached Shakespeare byte perplexity 12.31 +/- 0.20, compared with 12.53 +/- 0.21 for BRN global-copy. The paired difference was -0.224 +/- 0.031. This was not the preregistered success criterion, so it is a descriptive observation, not a claimed language-model improvement.','Body2'),P('The 48-way answer score is not directly comparable with byte perplexity. It is also a constrained selection task: the correct answer must be among the 48 listed values.','Small'),PageBreak()]

story += [P('What we achieved - and what remains','Section'),P('The achievement is a tested memory-to-answer mechanism: a byte decoder can make better use of a retrieved fact when BRN confidence controls how much that memory influences the answer. The underlying BRN read accuracy was the same for global-copy and confidence routing. That isolates the contribution to confidence-aware routing.','Body2')]
costrows=[[P('Measure','TableHead'),P('Confidence BRN','TableHead'),P('Comparison','TableHead')],[P('Estimated memory state','TableStrong'),P('2,370 bytes','TableCell'),P('Last-write: 17,850 bytes','TableCell')],[P('Decoder training time','TableStrong'),P('38.6 seconds/seed','TableCell'),P('BRN global-copy: 31.5 seconds','TableCell')],[P('Candidate ranking time','TableStrong'),P('4.13 seconds/test set','TableCell'),P('BRN global-copy: 3.69 seconds','TableCell')],[P('Trainable parameters','TableStrong'),P('97,285 total','TableCell'),P('Parser + decoder + gate','TableCell')]]
ct=Table(costrows,colWidths=[1.55*inch,1.75*inch,3.1*inch],repeatRows=1);ct.setStyle(base_table_style());story += [ct,Spacer(1,8),P('The trade-off','Subsection'),P('Confidence BRN used about 7.5 times less estimated memory state than last-write, but training and candidate ranking took longer than BRN global-copy. It is a capability result, not an across-the-board efficiency win. RSS was sampled at intervals during training and includes the shared process; it is not a model-isolated peak-memory measurement.','Body2'),P('What this does not show','Subsection'),P('It does not establish open-ended text generation, broad text understanding, continual learning across real documents, or superiority to Transformer language models. The Tiny Shakespeare decoder reference had about 13,000 parameters and a different training budget, compared with about 97,000 total parser-plus-decoder parameters here. Those perplexities are not a fair head-to-head comparison.','Body2'),P('The next experiment','Subsection'),P('Independently repeat the result with fresh seeds and a separately generated relational-text domain, including new held-out templates and entities. If the result holds, proceed to sequential documents and measure forgetting and update cost.','Body2'),P('Reproduction record','Subsection'),P('Experiment M09-BRN-BYTE-LM-V01. Configuration: m09_brn_byte_lm_v01.json. Runner: run_m09_brn_byte_lm_v01.py. Raw per-seed data: M09-BRN-BYTE-LM-V01_20261207_114116.json. The full technical report and chart are stored with the Neuron Research Lab experiment records.','Small'),Spacer(1,7),P('Interpretation in one line','Subsection')]
summarybox=Table([[P('We demonstrated a strong, reproducible way for confidence-aware relational memory to improve controlled fact answering by a byte decoder. We have not yet demonstrated a better general language model.','Callout')]],colWidths=[6.7*inch])
summarybox.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#E9F6F5')),('BOX',(0,0),(-1,-1),.6,TEAL),('LEFTPADDING',(0,0),(-1,-1),12),('RIGHTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),10)]))
story.append(summarybox)

doc=BriefDoc(OUT);doc.build(story);print(f'PDF={OUT}')
