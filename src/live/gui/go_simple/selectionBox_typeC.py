from gui.go_base import advanced_pyglet_groups, hit_boxes, text_control
from .scrollBar_typeA import scrollBar_typeA

import time
import pyglet
from collections import deque

#GUIO - 'selectionBox_typeC' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
GOBJECTSBUFFER_MAXLENGTH       = 50
INTERACTIONPROCESS_INTERVAL_NS = 5e6
ITEMUPDATEPROCESS_DELAY_NS     = 10e6
ITEMUPDATEPROCESS_TIMELIMIT_NS = 15e6
class selectionBox_typeC:
    def __init__(self, **kwargs):
        #[1]: Default GUI Parameters
        self.scaler        = kwargs['scaler']
        self.batch         = kwargs['batch']
        self.imageManager  = kwargs['imageManager']
        self.audioManager  = kwargs['audioManager']
        self.visualManager = kwargs['visualManager']
        
        #[2]: Group Order
        groupOrder = kwargs.get('groupOrder', None)
        if groupOrder is None:
            self.group_0 = kwargs['group_0']
            self.group_1 = kwargs['group_1']
            self.group_2 = kwargs['group_2']
            self.group_3 = kwargs['group_3']
            self.group_4 = kwargs['group_4']
            self.groupOrder = self.group_0.order
        else:
            self.groupOrder = groupOrder
            self.group_0 = pyglet.graphics.Group(order = self.groupOrder)
            self.group_1 = pyglet.graphics.Group(order = self.groupOrder+1)
            self.group_2 = pyglet.graphics.Group(order = self.groupOrder+2)
            self.group_3 = pyglet.graphics.Group(order = self.groupOrder+3)
            self.group_4 = pyglet.graphics.Group(order = self.groupOrder+4)
        
        #[3]: Object Parameters
        self.name      = kwargs.get('name',   None)
        self.xPos      = kwargs.get('xPos',   0); 
        self.yPos      = kwargs.get('yPos',   0)
        self.width     = kwargs.get('width',  0); 
        self.height    = kwargs.get('height', 0)
        self.style     = kwargs.get('style', 'styleA')
        self.fontSize  = int(kwargs.get('fontSize', 100)*self.scaler)
        self.textStyle = kwargs.get('textStyle', 'default')
        self.effectiveTextStyle = self.visualManager.getTextStyle('selectionBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle: 
            self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        self.scrollBarThickness = 100
        self.internalGOffset    = 50
        self.elementWidths      = kwargs.get("elementWidths", (self.width-self.scrollBarThickness-self.internalGOffset*3,))
        self.frameRadius        = kwargs.get('frameRadius', 10)
        self.elementHeight      = kwargs.get("elementHeight", 250)
        self.nColumns           = len(self.elementWidths)
        self.objectHitBox       = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)
        self.highlightColor_HOVERED    = self.visualManager.getFromColorTable('SELECTIONBOX_HOVERED')
        self.highlightColor_PRESSED    = self.visualManager.getFromColorTable('SELECTIONBOX_PRESSED')
        self.highlightColor_HOVEREDSEL = self.visualManager.getFromColorTable('SELECTIONBOX_HOVEREDSEL')
        self.highlightColor_SELECTED   = self.visualManager.getFromColorTable('SELECTIONBOX_SELECTED')
        
        #[4]: Object Functions
        self.hoverFunction           = kwargs.get('hoverFunction',           None)
        self.hoverEscapeFunction     = kwargs.get('hoverEscapeFunction',     None)
        self.pressFunction           = kwargs.get('pressFunction',           None)
        self.releaseFunction         = kwargs.get('releaseFunction',         None)
        self.selectionUpdateFunction = kwargs.get('selectionUpdateFunction', None)

        #[5]: Graphics Objects
        #---[5-1]: Base Shapes
        self.displayBox = (self.xPos+self.internalGOffset, self.yPos+self.scrollBarThickness+self.internalGOffset*2, self.width-self.scrollBarThickness-self.internalGOffset*3, self.height-self.scrollBarThickness-self.internalGOffset*3-self.elementHeight)
        self.displayBox_hitBox = hit_boxes.hitBox_Rectangular(self.displayBox[0], self.displayBox[1], self.displayBox[2], self.displayBox[3])
        self.images = {'DEFAULT':      self.imageManager.getImageByCode(f"selectionBox_typeC_{self.style}_DEFAULT",      self.width*self.scaler, self.height*self.scaler, objectSpecificCode = f"{self.frameRadius}"),
                       'HOVERED':      self.imageManager.getImageByCode(f"selectionBox_typeC_{self.style}_HOVERED",      self.width*self.scaler, self.height*self.scaler, objectSpecificCode = f"{self.frameRadius}"),
                       'INACTIVEMASK': self.imageManager.getImageByCode(f"selectionBox_typeA_{self.style}_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler, objectSpecificCode = f"{self.frameRadius}")}
        self.frameSprite  = pyglet.sprite.Sprite(x = self.xPos*self.scaler, y = self.yPos*self.scaler, img = self.images['DEFAULT'][0],      batch = self.batch, group = self.group_0)
        self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos*self.scaler, y = self.yPos*self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_4); self.inactiveMask.visible = False
        self.display_shapes_titleDivider = pyglet.shapes.Line(x     = self.displayBox[0]*self.scaler,                      
                                                              x2    = (self.displayBox[0]+self.displayBox[2])*self.scaler, 
                                                              y     = (self.displayBox[1]+self.displayBox[3])*self.scaler, 
                                                              y2    = (self.displayBox[1]+self.displayBox[3])*self.scaler, 
                                                              width = 1, 
                                                              color = self.visualManager.getFromColorTable('SELECTIONBOX_TITLEDIVIDER'), 
                                                              batch = self.batch, 
                                                              group = self.group_1)
        
        #---[5-2]: Scroll Bar
        if groupOrder is None:
            sb_kwargs = {'group_0': self.group_1,
                         'group_1': self.group_2,
                         'group_2': self.group_3}
        else:
            sb_kwargs = {'groupOrder': self.groupOrder+1}
        self.scrollBar_H = scrollBar_typeA(scaler                  = self.scaler, 
                                           batch                   = self.batch, 
                                           imageManager            = self.imageManager, 
                                           audioManager            = self.audioManager, 
                                           visualManager           = self.visualManager,
                                           xPos                    = self.xPos+self.internalGOffset, 
                                           yPos                    = self.yPos+self.internalGOffset, 
                                           width                   = self.width-self.internalGOffset*3-self.scrollBarThickness, 
                                           height                  = self.scrollBarThickness,
                                           align                   = 'horizontal', 
                                           style                   = "styleA", 
                                           **sb_kwargs, 
                                           viewRangeUpdateFunction = self.__onViewRangeUpdate_ScrollBar)
        self.scrollBar_V = scrollBar_typeA(scaler                  = self.scaler, 
                                           batch                   = self.batch, 
                                           imageManager            = self.imageManager, 
                                           audioManager            = self.audioManager, 
                                           visualManager           = self.visualManager,
                                           xPos                    = self.xPos+self.width-self.internalGOffset-self.scrollBarThickness, 
                                           yPos                    = self.yPos+self.internalGOffset*2+self.scrollBarThickness, 
                                           width                   = self.height-self.internalGOffset*3-self.scrollBarThickness, 
                                           height                  = self.scrollBarThickness,
                                           align                   = 'vertical', 
                                           style                   = "styleA", 
                                           **sb_kwargs, 
                                           viewRangeUpdateFunction = self.__onViewRangeUpdate_ScrollBar)
        
        #---[5-3]: Camera Groups
        if groupOrder is None:
            cg_kwargs = {'order':             self.groupOrder+1,
                         'parentCameraGroup': self.group_0}
        else:
            cg_kwargs = {'order': self.groupOrder+1}
        self.display_camGroup_titles = advanced_pyglet_groups.cameraGroup(window = kwargs['windowInstance'], 
                                                                                   **cg_kwargs,
                                                                                   viewport_x      = self.displayBox[0]*self.scaler, 
                                                                                   viewport_y      = (self.displayBox[1]+self.displayBox[3])*self.scaler, 
                                                                                   viewport_width  = self.displayBox[2]*self.scaler,
                                                                                   viewport_height = self.elementHeight*self.scaler,
                                                                                   projection_x0   = 0, 
                                                                                   projection_x1   = self.displayBox[2]*self.scaler, 
                                                                                   projection_y0   = 0,
                                                                                   projection_y1   = self.elementHeight*self.scaler)
        self.display_camGroup_elements = advanced_pyglet_groups.cameraGroup(window = kwargs['windowInstance'], 
                                                                                     **cg_kwargs,
                                                                                     viewport_x      = self.displayBox[0]*self.scaler, 
                                                                                     viewport_y      = self.displayBox[1]*self.scaler, 
                                                                                     viewport_width  = self.displayBox[2]*self.scaler, 
                                                                                     viewport_height = self.displayBox[3]*self.scaler,
                                                                                     projection_x0   = 0, 
                                                                                     projection_x1   = self.displayBox[2]*self.scaler,
                                                                                     projection_y0   = 0, 
                                                                                     projection_y1  = 1)

        #---[5-4]: Column Titles
        self.columnTitles = []
        ct_currentX = 0
        for eWidth in self.elementWidths:
            ct = {'text':       "",
                  'textAnchor': 'CENTER',
                  'textStyles': None,
                  'textElement': text_control.textObject_SL(scaler              = self.scaler, 
                                                                      batch               = self.batch, 
                                                                      group               = self.display_camGroup_titles, 
                                                                      text                = "-", 
                                                                      defaultTextStyle    = self.effectiveTextStyle['DEFAULT'], 
                                                                      auxillaryTextStyles = self.effectiveTextStyle,
                                                                      xPos                = ct_currentX, 
                                                                      yPos                = 0, 
                                                                      width               = eWidth, 
                                                                      height              = self.elementHeight,
                                                                      showElementBox      = False, 
                                                                      anchor              = 'CENTER')}
            self.columnTitles.append(ct)
            ct_currentX += eWidth

        #[6]: Display Control
        self.displayProjectionWidth_Max  = self.displayBox[2]*self.scaler
        self.displayProjectionHeight_Max = self.displayBox[3]*self.scaler
        self.displayTargetWidth_Max      = sum(self.elementWidths)*self.scaler
        self.displayTargetHeight_Max     = 0
        self.displayProjection           = [0, 0, self.displayProjectionWidth_Max, self.displayProjectionHeight_Max]
        self.textElementsBuffer      = dict()
        self.textElementsBuffer_keys = list()
        self.hlShapeBuffer           = list()
        self.updateQueue             = set()

        #[7]: Selection Data
        """
        [Key]: Item ID
        [Value][0]: Display Text
        [Value][1]: Text Style (List of tuples [0]: targetRange, [1]: styleCode)
        [Value][2]: Text Element SL
        [Value][3]: Highlight Shape
        """
        self.selectionList                    = dict()
        self.selectedKeys                     = dict()
        self.selectedKeysList                 = list()
        self.displayTargets                   = dict()
        self.displayTargetsList               = list()
        self.displayTargets_visibleIndexRange = None
        self.multiSelect                      = kwargs.get("multiSelect",                 False)
        self.singularSelect_allowRelease      = kwargs.get("singularSelect_allowRelease", True)

        #[8]: User Interaction Control
        self.interactionHandler_lastProcessed_ns = 0
        self.mouseScrollDY          = 0
        self.mouseScrollDX          = 0
        self.mouseScroll_lastRelY   = None
        self.mouseScroll_lastRelX   = None
        self.previousHoveredItemKey = None
        self.scrollBarUpdated       = False

        #[9]: Object Status
        self.status      = "DEFAULT"
        self.hidden      = False
        self.deactivated = False

        #[10]: Internal Hashed Functions
        self.__mouseEventHandlers = {'HOVERENTERED': self.__hme_HOVERENTERED,
                                     'HOVERESCAPED': self.__hme_HOVERESCAPED,
                                     'PRESSED':      self.__hme_PRESSED,
                                     'RELEASED':     self.__hme_RELEASED,
                                     'MOVED':        self.__hme_MOVED,
                                     'DRAGGED':      self.__hme_DRAGGED,
                                     'SCROLLED':     self.__hme_SCROLLED}

        #[11]: Post-Initialization Action
        self.__updateDisplayElements()

    def process(self, t_elapsed_ns):
        #[1]: Interaction Control
        mScrolled = (self.mouseScrollDY != 0)
        sbUpdated = (self.scrollBarUpdated)
        if (mScrolled or sbUpdated) and INTERACTIONPROCESS_INTERVAL_NS <= time.perf_counter_ns()-self.interactionHandler_lastProcessed_ns:
            #[1-1]: Mouse Scroll Interpreation
            if mScrolled:
                #[1-1-1]: ViewRange Update
                dp_y0, dp_y1 = self.displayProjection[1], self.displayProjection[3]
                pDelta       = round(self.mouseScrollDY*self.elementHeight/4*self.scaler, 1)
                newDP_y0     = dp_y0+pDelta
                newDP_y1     = dp_y1+pDelta
                newDP_y0, newDP_y1 = self.__filterDisplayViewRange(newDP0 = newDP_y0, newDP1 = newDP_y1, direction = 'y')
                if newDP_y0 != dp_y0 or newDP_y1 != dp_y1:
                    self.displayProjection[1] = newDP_y0
                    self.displayProjection[3] = newDP_y1
                    self.__onViewRangeUpdate(byScrollBar=False)

                #[1-2-1]: Item Hover Target Computation
                self.__findHoveredItem(self.mouseScroll_lastRelY)
                self.mouseScrollDY = 0

            #[1-2]: Scrollbar Update Interpreation
            if sbUpdated:
                #[1-2-1]: ScrollBar View Range
                viewRange_x_sb = self.scrollBar_H.getViewRange(asInverse = False)
                viewRange_y_sb = self.scrollBar_V.getViewRange(asInverse = False)
                newDP_x0, newDP_x1 = self.__filterDisplayViewRange(newDP0    = viewRange_x_sb[0]/100*self.displayTargetWidth_Max, 
                                                                   newDP1    = viewRange_x_sb[1]/100*self.displayTargetWidth_Max, 
                                                                   direction = 'x')
                newDP_y0, newDP_y1 = self.__filterDisplayViewRange(newDP0    = viewRange_y_sb[0]/100*self.displayTargetHeight_Max, 
                                                                   newDP1    = viewRange_y_sb[1]/100*self.displayTargetHeight_Max, 
                                                                   direction = 'y')

                #[1-2-2]: Apply New View Range
                self.displayProjection = [newDP_x0, newDP_y0, newDP_x1, newDP_y1]
                self.__onViewRangeUpdate(byScrollBar=True)

                #[1-2-3]: Scroll Bar Updated Flag
                self.scrollBarUpdated = False

            #[1-3]: Update Timer
            self.interactionHandler_lastProcessed_ns = time.perf_counter_ns()

        #[2]: Items Update
        if ITEMUPDATEPROCESS_DELAY_NS <= time.perf_counter_ns()-self.interactionHandler_lastProcessed_ns:
            #[2-1]: Instances
            dts         = self.displayTargetsList
            dts_viRange = self.displayTargets_visibleIndexRange
            uQueue      = self.updateQueue
            func_uItem  = self.__updateItem
            selList     = self.selectionList

            #[2-2]: Targets Determination (Priority: hide → visible → rest)
            queue_hide    = deque()
            queue_visible = deque()
            queue_rest    = deque()
            if dts_viRange is not None:
                visible_keys = set(dts[dts_viRange[0]:dts_viRange[1]+1])
            else:
                visible_keys = set()
            for iKey in uQueue:
                item = selList[iKey]
                if item['_rowHide'] and item['textElement'] is not None:
                    queue_hide.append(iKey)
                elif iKey in visible_keys:
                    queue_visible.append(iKey)
                else:
                    queue_rest.append(iKey)
            queue_targets = deque()
            queue_targets.extend(queue_hide)
            queue_targets.extend(queue_visible)
            queue_targets.extend(queue_rest)

            #[2-3]: Queue Processing
            t_beg_ns = time.perf_counter_ns()
            while queue_targets and time.perf_counter_ns()-t_beg_ns < ITEMUPDATEPROCESS_TIMELIMIT_NS:
                iKey = queue_targets.popleft()
                func_uItem(itemKey = iKey)
                uQueue.remove(iKey)

    def __filterDisplayViewRange(self, newDP0, newDP1, direction):
        #[1]: Limiting Parameters
        if direction == 'x':
            dpLength_max = self.displayProjectionWidth_Max
            dtLength_max = self.displayTargetWidth_Max
        elif direction == 'y':
            dpLength_max = self.displayProjectionHeight_Max
            dtLength_max = self.displayTargetHeight_Max
        else:
            return None

        #[2]: Length Check
        newDPLength    = newDP1 - newDP0
        requiredLength = min(dpLength_max, dtLength_max)
        if newDPLength != requiredLength:
            newDP1 = newDP0 + requiredLength

        #[3]: Limit Check
        belowZeroD = -newDP0
        aboveMaxD  = newDP1-dtLength_max
        if 0 < belowZeroD: 
            newDP0 = 0
            newDP1 = newDP1+belowZeroD
        if 0 < aboveMaxD:  
            newDP0 = newDP0-aboveMaxD
            newDP1 = dtLength_max

        #[4]: Return New Values
        return (newDP0, newDP1)

    def __updateItem(self, itemKey):
        #[1]: Instances
        teb      = self.textElementsBuffer
        teb_keys = self.textElementsBuffer_keys
        hsb      = self.hlShapeBuffer
        selList  = self.selectionList
        item = selList[itemKey]
        item_text       = item['text']
        item_textAnchor = item['textAnchor']
        item_textStyles = item['textStyles']
        item_tes        = item['textElement']
        item_hls        = item['highlightShape']
        item_display    = not(item['_rowHide'])
        item_hls_status = item['_hlsStatus']
        item_yCoord     = item['_yCoord']

        #[2]: Text Element & HighlightShape Initialization
        if item_tes is None and item_display:
            #[2-1]: Text Elements Initialization
            #---[2-1-1]: Load from buffer
            if teb:
                bufferKey = itemKey if (itemKey in teb) else teb_keys[0]
                tes = teb.pop(bufferKey)
                teb_keys.remove(bufferKey)
                xCoord = 0
                for cIndex, eWidth in enumerate(self.elementWidths):
                    te = tes[cIndex]
                    if te.getWidth() != eWidth:                     te.changeSize(width = eWidth)
                    if te.xPos != xCoord or te.yPos != item_yCoord: te.moveTo(x = xCoord, y = item_yCoord)
                    te.show()
                    xCoord += eWidth
            #---[2-1-2]: Generate new text element instance
            else:
                tes    = []
                xCoord = 0
                for cIndex, eWidth in enumerate(self.elementWidths):
                    te = text_control.textObject_SL(scaler              = self.scaler, 
                                                              batch               = self.batch, 
                                                              group               = self.display_camGroup_elements, 
                                                              text                = "", 
                                                              defaultTextStyle    = self.effectiveTextStyle['DEFAULT'], 
                                                              auxillaryTextStyles = self.effectiveTextStyle,
                                                              xPos                = xCoord, 
                                                              yPos                = item_yCoord, 
                                                              width               = eWidth, 
                                                              height              = self.elementHeight, 
                                                              showElementBox      = False, 
                                                              anchor              = item_textAnchor[cIndex])
                    tes.append(te)
                    xCoord += eWidth
            #---[2-1-3]: Text Updates
            for cIndex, te in enumerate(tes):
                text_eff    = self.visualManager.extractText(item_text[cIndex])
                text_styles = item_textStyles[cIndex]
                if te.getText() != text_eff: 
                    te.setText(text_eff)
                if text_styles is None: 
                    te.editTextStyle('all', 'DEFAULT')
                else:
                    for tRange, tCode in text_styles:
                        if tCode in self.effectiveTextStyle: te.editTextStyle(tRange, tCode)
                        else:                                te.editTextStyle(tRange, 'DEFAULT')
            #[2-2]: Highlight Shape
            #---[2-2-1]: Load from buffer
            if hsb:
                hlShape = hsb.pop(-1)
                hls_new_y     = item_yCoord*self.scaler
                hls_new_color = item_hls_status[1]
                if hlShape.y     != hls_new_y:     hlShape.y     = hls_new_y
                if hlShape.color != hls_new_color: hlShape.color = hls_new_color
            #---[2-2-2]: Generate new shape instance
            else:
                hlShape = pyglet.shapes.Rectangle(x      = 0, 
                                                  y      = item_yCoord*self.scaler, 
                                                  width  = self.displayTargetWidth_Max, 
                                                  height = self.elementHeight*self.scaler, 
                                                  batch  = self.batch, 
                                                  group  = self.display_camGroup_elements, 
                                                  color  = item_hls_status[1])
            hlShape.visible = item_hls_status[0]
            #[2-3]: Finally
            item['textElement']    = tes
            item['highlightShape'] = hlShape

        #[3]: Visibility & Coordinates Update
        else:
            #[3-1]: Is Visible
            if item_display:
                #[3-1-1]: Coordinates
                if item_tes is not None:
                    y_te_new  = item_yCoord
                    y_hls_new = item_yCoord*self.scaler
                    for te in item_tes:
                        if te.yPos != y_te_new: 
                            te.moveTo(y = y_te_new)
                    if item_hls.y != y_hls_new: 
                        item_hls.y = y_hls_new
                #[3-1-2]: Highlight Shape Update
                hls_new_visible = item_hls_status[0]
                hls_new_color   = item_hls_status[1]
                if item_hls.visible != hls_new_visible: item_hls.visible = hls_new_visible
                if item_hls.color   != hls_new_color:   item_hls.color   = hls_new_color

            #[3-2]: Is Not Visible
            else:
                if item_tes is None: 
                    return
                #[3-2-1]: Add to buffer
                for te in item_tes: 
                    te.hide()
                item_hls.visible = False
                teb[itemKey] = item_tes
                teb_keys.append(itemKey)
                hsb.append(item_hls)
                #[3-2-2]: Remove oldest items in the buffer if overflowed
                while GOBJECTSBUFFER_MAXLENGTH <= len(teb):
                    itemKey_oldest = teb_keys.pop(0)
                    for te in teb[itemKey_oldest]: te.delete()
                    teb.pop(itemKey_oldest)
                    hsb.pop(0).delete()
                #[3-2-3]: Finally
                item['textElement']    = None
                item['highlightShape'] = None

    def handleMouseEvent(self, event):
        if self.hidden: 
            return
        if event['eType'] in self.__mouseEventHandlers: 
            self.__mouseEventHandlers[event['eType']](event = event, active= (not self.deactivated))
    def __hme_HOVERENTERED(self, event, active=True):
        self.status = "HOVERED"
        if active:
            self.audioManager.playAudioByCode('selectionBox_typeC_HOVERED_A')
            self.frameSprite.image = self.images[self.status][0]
            if self.hoverFunction: self.hoverFunction(self)
    def __hme_HOVERESCAPED(self, event, active=True):
        self.status = "DEFAULT"
        if active:
            self.frameSprite.image = self.images[self.status][0]
            self.__releaseHoveredItem()
            if self.scrollBar_H.status == 'HOVERED': self.scrollBar_H.handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']})
            if self.scrollBar_V.status == 'HOVERED': self.scrollBar_V.handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']})
    def __hme_PRESSED(self, event, active=True):
        if active:
            if   self.scrollBar_H.isTouched(event['x'], event['y']): self.scrollBar_H.handleMouseEvent(event)
            elif self.scrollBar_V.isTouched(event['x'], event['y']): self.scrollBar_V.handleMouseEvent(event)
            else:
                self.audioManager.playAudioByCode('selectionBox_typeC_PRESSED_A')
                self.status = "PRESSED"
                if self.pressFunction: self.pressFunction(self)
                self.__pressHoveredItem()
        else:
            self.status = "PRESSED"
    def __hme_RELEASED(self, event, active=True):
        if active:
            if   self.scrollBar_H.status == 'PRESSED': self.scrollBar_H.handleMouseEvent(event)
            elif self.scrollBar_V.status == 'PRESSED': self.scrollBar_V.handleMouseEvent(event)
            elif self.status == "PRESSED":
                self.audioManager.playAudioByCode('selectionBox_typeC_RELEASED_A')
                self.status = "HOVERED"
                self.frameSprite.image = self.images[self.status][0]
                if self.displayBox_hitBox.isTouched(event['x'], event['y']): self.__selectHoveredItem(relativeY=(event['y']-self.displayBox[1])*self.scaler)
                else:                                                         self.__releaseHoveredItem()
        else:
            if self.status == "PRESSED": self.status = "HOVERED"
    def __hme_MOVED(self, event, active=True):
        if active:
            if self.scrollBar_H.status == 'HOVERED':
                if not self.scrollBar_H.isTouched(event['x'], event['y']): 
                    self.scrollBar_H.handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']})
            else:
                if self.scrollBar_H.isTouched(event['x'], event['y']): 
                    self.scrollBar_H.handleMouseEvent({'eType': "HOVERENTERED", 'x': event['x'], 'y': event['y']})
            if self.scrollBar_V.status == 'HOVERED':
                if not self.scrollBar_V.isTouched(event['x'], event['y']): 
                    self.scrollBar_V.handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']})
            else:
                if self.scrollBar_V.isTouched(event['x'], event['y']): 
                    self.scrollBar_V.handleMouseEvent({'eType': "HOVERENTERED", 'x': event['x'], 'y': event['y']})
            if self.displayBox_hitBox.isTouched(event['x'], event['y']): self.__findHoveredItem(relativeY=(event['y']-self.displayBox[1])*self.scaler)
            else:                                                        self.__releaseHoveredItem()
    def __hme_DRAGGED(self, event, active=True):
        if active:
            if   self.scrollBar_H.status == 'PRESSED': self.scrollBar_H.handleMouseEvent(event)
            elif self.scrollBar_V.status == 'PRESSED': self.scrollBar_V.handleMouseEvent(event)
    def __hme_SCROLLED(self, event, active=True):
        if active:
            if self.displayBox_hitBox.isTouched(event['x'], event['y']):
                self.mouseScrollDX += event['scroll_x']
                self.mouseScrollDY += event['scroll_y']
                self.mouseScroll_lastRelX = (event['x']-self.displayBox[0])*self.scaler
                self.mouseScroll_lastRelY = (event['y']-self.displayBox[1])*self.scaler
    
    def handleKeyEvent(self, event): 
        pass
    
    def show(self):
        self.hidden = False
        self.frameSprite.visible = True
        self.display_camGroup_titles.show()
        self.display_camGroup_elements.show()
        self.scrollBar_H.show()
        self.scrollBar_V.show()
        self.display_shapes_titleDivider.visible = True
        if self.deactivated: 
            self.inactiveMask.visible = True

    def hide(self):
        self.hidden = True
        self.frameSprite.visible = False
        self.display_camGroup_titles.hide()
        self.display_camGroup_elements.hide()
        self.scrollBar_H.hide()
        self.scrollBar_V.hide()
        self.inactiveMask.visible = False
        self.display_shapes_titleDivider.visible = False
        self.__releaseHoveredItem()

    def moveTo(self, x, y): #LATER
        self.xPos = x; self.yPos = y
        self.frameSprite.position  = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
        self.inactiveMask.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.inactiveMask.z)
        self.objectHitBox.reposition(xPos = self.xPos, yPos = self.yPos)
        self.scrollBar_H.moveTo(x = self.xPos+self.internalGOffset, y = self.yPos+self.internalGOffset)
        self.scrollBar_V.moveTo(x = self.xPos+self.width-self.internalGOffset-self.scrollBarThickness, y = self.yPos+self.internalGOffset*2+self.scrollBarThickness)
        self.displayBox = (self.xPos+self.internalGOffset, self.yPos+self.scrollBarThickness+self.internalGOffset*2, self.width-self.scrollBarThickness-self.internalGOffset*3, self.height-self.scrollBarThickness-self.internalGOffset*3)
        self.displayBox_hitBox.reposition(xPos = self.displayBox[0], yPos = self.displayBox[1])
        self.display_camGroup_titles.updateViewport(viewport_x=self.displayBox[0]*self.scaler, viewport_y=(self.displayBox[1]+self.displayBox[3])*self.scaler)
        self.display_camGroup_elements.updateViewport(viewport_x=self.displayBox[0]*self.scaler, viewport_y=self.displayBox[1]*self.scaler)

    def resize(self, width, height): #LATER
        self.width  = width
        self.height = height

        self.objectHitBox.resize(width = self.width, height = self.height)
        self.displayBox = (self.xPos+self.internalGOffset, self.yPos+self.scrollBarThickness+self.internalGOffset*2, self.width-self.scrollBarThickness-self.internalGOffset*3, self.height-self.scrollBarThickness-self.internalGOffset*3-self.elementHeight)
        self.displayBox_hitBox.resize(width = self.displayBox[2], height = self.displayBox[3])

        self.images['DEFAULT']      = self.imageManager.getImageByCode("selectionBox_typeC_"+self.style+"_DEFAULT",      self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.frameRadius))
        self.images['HOVERED']      = self.imageManager.getImageByCode("selectionBox_typeC_"+self.style+"_HOVERED",      self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.frameRadius))
        self.images['INACTIVEMASK'] = self.imageManager.getImageByCode("selectionBox_typeC_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.frameRadius))
        self.frameSprite.image  = self.images[self.status][0]
        self.inactiveMask.image = self.images['INACTIVEMASK'][0]

        self.scrollBar_H.resize(self.width-self.internalGOffset*3-self.scrollBarThickness, self.scrollBar.height)
        self.scrollBar_H.moveTo(x = self.xPos+self.internalGOffset, y = self.yPos+self.internalGOffset)
        self.scrollBar_V.resize(self.height-self.internalGOffset*3-self.scrollBarThickness, self.scrollBar.height)
        self.scrollBar_V.moveTo(x = self.xPos+self.width-self.internalGOffset-self.scrollBarThickness, y = self.yPos+self.internalGOffset*2+self.scrollBarThickness)
            
        self.display_camGroup_titles.updateViewport(viewport_width = self.displayBox[2]*self.scaler)
        self.display_camGroup_elements.updateViewport(viewport_width = self.displayBox[2]*self.scaler, viewport_height = self.displayBox[3]*self.scaler)

        self.__updateDisplayElements()

    def activate(self):
        self.deactivated          = False
        self.inactiveMask.visible = False
        self.frameSprite.image    = self.images[self.status][0]

    def deactivate(self):
        self.deactivated = True
        if not self.hidden: 
            self.inactiveMask.visible = True

    def addTextStyle(self, textStyleCode, textStyle):
        self.effectiveTextStyle[textStyleCode]              = textStyle.copy()
        self.effectiveTextStyle[textStyleCode]['font_size'] = self.fontSize
        etStyle_toApply = self.effectiveTextStyle[textStyleCode]
        for item in self.selectionList.values():
            item_te = item['textElement']
            if item_te is None:
                continue
            for te_col in item_te: 
                te_col.addTextStyle(textStyleCode, etStyle_toApply)

    #<Column Titles Control>
    def editColumnTitles(self, columnTitles):
        cts_current = self.columnTitles
        for cIndex, ct in enumerate(columnTitles):
            ct_current = cts_current[cIndex]
            if 'textAnchor' in ct: 
                ct_current['textAnchor'] = ct['textAnchor']
                ct_current['textElement'].setAnchor(ct['textAnchor'])
            if 'text' in ct: 
                ct_current['text'] = ct['text']
                ct_current['textElement'].setText(self.visualManager.extractText(ct['text']))
            if 'textStyles' in ct:
                ct_current['textStyles'] =ct['textStyles']
                for textStyle in ct['textStyles']:
                    targetRange, targetCode = textStyle
                    if targetCode in self.effectiveTextStyle: ct_current['textElement'].editTextStyle(targetRange, targetCode)
                    else:                                     ct_current['textElement'].editTextStyle(targetRange, 'DEFAULT')

    #<Selection List Control>
    def setSelectionList(self, selectionList, displayTargets = None, keepSelected = False, callSelectionUpdateFunction = True):
        selList = self.selectionList

        #[1]: If Selected Keys are to be conserved, save a copy of the previsouly selected keys list
        if keepSelected: 
            selectedKeysList_prev = self.selectedKeysList
            self.selectedKeysList = []

        #[2]: Initialize SelectionList and Display Control Variables
        self.clearSelectionList(callSelectionUpdateFunction = False)
        self.previousHoveredItemKey = None

        #[3]: Update Selection List
        cRange = range (0, self.nColumns)
        for rIndex, itemKey in enumerate(selectionList):
            item = selectionList[itemKey]
            selList[itemKey] = {'text':           [item[cIndex]['text']                     for cIndex in cRange],
                                'textStyles':     [item[cIndex].get('textStyles', None)     for cIndex in cRange],
                                'textAnchor':     [item[cIndex].get('textAnchor', 'CENTER') for cIndex in cRange],
                                'textElement':    None,
                                'highlightShape': None,
                                'index':          rIndex,
                                '_rowHide':       False,
                                '_yCoord':        0,
                                '_hlsStatus':     [False, self.highlightColor_HOVERED]}
        self.updateQueue.update(selectionList)

        #[4]: Add back selected items that are still existing
        if keepSelected:
            selKeys = self.selectedKeys
            selectedKeysList_stillExisting = (itemKey for itemKey in selectedKeysList_prev if (itemKey in self.selectionList))
            for index, itemKey in enumerate(selectedKeysList_stillExisting):
                selKeys[itemKey] = index
                selList[itemKey]['_hlsStatus'] = [True, self.highlightColor_SELECTED]
                self.selectedKeysList.append(itemKey)

        #[5]: Post SelectionList Update Actions
        if displayTargets is None: self.__updateDisplayElements()
        else:                      self.setDisplayTargets(displayTargets)
        
        #[6]: Call Selection Update Function if needed
        if callSelectionUpdateFunction and self.selectionUpdateFunction is not None: 
            self.selectionUpdateFunction(self)

    def clearSelectionList(self, callSelectionUpdateFunction = True):
        #[1]: Initialize SelectionList and Display Control Variables
        self.displayTargetHeight_Max = 0
        self.displayProjection = [0, 0, self.displayProjectionWidth_Max, self.displayProjectionHeight_Max]

        #[2]: Text Elements Delete
        for item in self.selectionList.values():
            item_tes = item['textElement']
            if item_tes is None: 
                continue
            for te in item_tes: 
                te.delete()
        for tes in self.textElementsBuffer.values():
            for te in tes: te.delete()
        for hls in self.hlShapeBuffer: hls.delete()
        
        #[3]: Data Clearing
        self.textElementsBuffer.clear()
        self.textElementsBuffer_keys.clear()
        self.hlShapeBuffer.clear()
        self.selectionList.clear()
        self.selectedKeys.clear()
        self.selectedKeysList.clear()
        self.displayTargets.clear()
        self.displayTargetsList.clear()
        self.displayTargets_visibleIndexRange = None
        self.updateQueue.clear()

        #[4]: Reset ViewRange
        self.__onViewRangeUpdate()

        #[5]: Call Selection Update Function if needed
        if callSelectionUpdateFunction and self.selectionUpdateFunction is not None: 
            self.selectionUpdateFunction(self)

    def editSelectionListItem(self, itemKey, item, columnIndex):
        selList = self.selectionList
        if itemKey not in selList:       return
        if self.nColumns <= columnIndex: return

        item_current = selList[itemKey]
        item_current_t  = item_current['text']
        item_current_te = item_current['textElement']
        item_current_ts = item_current['textStyles']
        item_current_ta = item_current['textAnchor']
        item_current_t_this  = item_current_t[columnIndex]
        item_current_ts_this = item_current_ts[columnIndex]
        item_current_ta_this = item_current_ta[columnIndex]

        #Update need check
        updated_text       = False
        updated_textStyles = False
        updated_textAnchor = False
        if 'text' in item and item['text'] != item_current_t_this:  
            item_current_t[columnIndex] = item['text'];       
            updated_text       = True
            updated_textStyles = True
        if 'textStyles' in item and item['textStyles'] != item_current_ts_this: 
            item_current_ts[columnIndex] = item['textStyles']
            updated_textStyles = True
        if 'textAnchor' in item and item['textAnchor'] != item_current_ta_this: 
            item_current_ta[columnIndex] = item['textAnchor']
            updated_textAnchor = True

        #Contents Update (Only needs to be handled here if textElement is already initialized)
        if item_current_te is None: 
            return
        item_current_t_this  = item_current_t[columnIndex]
        item_current_te_this = item_current_te[columnIndex]
        item_current_ts_this = item_current_ts[columnIndex]
        item_current_ta_this = item_current_ta[columnIndex]
        effectiveText = self.visualManager.extractText(item_current_t_this)
        #---[1]: Text Anchor
        if updated_textAnchor: 
            item_current_te_this.setAnchor(item_current_ta_this)
        #---[2]: Text
        if updated_text: 
            item_current_te_this.setText(effectiveText)
        #---[3]: Text Styles
        if updated_textStyles:
            if item_current_ts_this is None: 
                item_current_te_this.editTextStyle((0, len(effectiveText)), 'DEFAULT')
            else:
                for targetRange, targetCode in item_current_ts_this:
                    if targetCode in self.effectiveTextStyle: item_current_te_this.editTextStyle(targetRange, targetCode)
                    else:                                     item_current_te_this.editTextStyle(targetRange, 'DEFAULT')
                
    def getSelectionListItemInfo(self, itemKey, columnIndex = None):
        selList = self.selectionList
        nCols   = self.nColumns

        if itemKey not in selList:                             return None
        if columnIndex is not None and nCols <= columnIndex: return None

        item  = selList[itemKey]
        if columnIndex is None:
            item_return = {'text':          item['text'].copy(),
                           'effectiveText': [None]*nCols,
                           'textStyles':    item['textStyles'].copy(), 
                           'textAnchor':    item['textAnchor'].copy(), 
                           'index':         item['index'], 
                           'isSelected':    itemKey in self.selectedKeys}
            item_tes = item['textElement']
            if item_tes is not None: 
                item_return['effectiveText'] = [item_te.getText() for item_te in item_tes]
        else:
            item_return = {'text':          item['text'][columnIndex],
                           'effectiveText': None,
                           'textStyles':    item['textStyles'][columnIndex], 
                           'textAnchor':    item['textAnchor'][columnIndex], 
                           'index':         item['index'],
                           'isSelected':    itemKey in self.selectedKeys}
            item_tes = item['textElement']
            if item_tes is not None: 
                item_return['effectiveText'] = item_tes[columnIndex].getText()

        return item_return

    def getSelectionList(self):
        returnDict = dict()
        nCols      = self.nColumns
        for itemKey, item in self.selectionList.items():
            returnDict_item = {'text':          item['text'].copy(),
                               'effectiveText': [None]*nCols,
                               'textStyles':    item['textStyles'].copy(), 
                               'textAnchor':    item['textAnchor'].copy(),
                               'index':         item['index'], 
                               'isSelected':    itemKey in self.selectedKeys}
            item_tes = item['textElement']
            if item_tes is not None: 
                returnDict_item['effectiveText'] = [item_te.getText() for item_te in item_tes]
            returnDict[itemKey] = returnDict_item
        return returnDict

    def getSelectionListKeys(self):
        return list(self.selectionList)



    #<Display Target Control>
    def setDisplayTargets(self, displayTargets, resetViewPosition = True):
        #[1]: Hide all items
        selList = self.selectionList
        for itemKey in self.displayTargets: 
            selList[itemKey]['_rowHide'] = True
        self.updateQueue.update(self.displayTargets)
        self.displayTargets_visibleIndexRange = None

        #[2]: Update display targets
        dispTargets    = self.displayTargets
        dispTargetList = self.displayTargetsList
        dispTargets.clear()
        dispTargetList.clear()
        if displayTargets == 'all':
            for index, key in enumerate(self.selectionList): dispTargets[key] = index
            dispTargetList.extend(self.selectionList)
        else:
            for index, key in enumerate(displayTargets): dispTargets[key] = index
            dispTargetList.extend(displayTargets)

        #[3]: Update Display Elements
        self.__updateDisplayElements(resetViewPosition = resetViewPosition)

    def getDisplayTargets(self):
        return self.displayTargetsList.copy()


    #<Selected Items Control>
    def addSelected(self, itemKey, additionType = 0, callSelectionUpdateFunction = True):
        #[1]: Instances
        selKeys     = self.selectedKeys
        selKeysList = self.selectedKeysList
        selList     = self.selectionList

        #[2]: Item Key Check
        if itemKey not in selList or itemKey in selKeys: 
            return False

        #[3]: Previous Selection Release If MultiSelect Is Not Allowed
        if not self.multiSelect: 
            self.clearSelected(callSelectionUpdateFunction = callSelectionUpdateFunction)

        #[4]: Selection Update
        selKeys[itemKey] = len(selKeys)
        selKeysList.append(itemKey)
        item = selList[itemKey]
        item['_hlsStatus'][0] = True
        if   additionType == 0: item['_hlsStatus'][1] = self.highlightColor_SELECTED
        elif additionType == 1: item['_hlsStatus'][1] = self.highlightColor_HOVEREDSEL
        self.updateQueue.add(itemKey)

        #[5]: Selection Update Function
        if callSelectionUpdateFunction and self.selectionUpdateFunction is not None: 
            self.selectionUpdateFunction(self)

        #[6]: Result Return
        return True

    def removeSelected(self, itemKey, removalType = 0, callSelectionUpdateFunction = True):
        #[1]: Instances
        selKeys     = self.selectedKeys
        selKeysList = self.selectedKeysList
        selList     = self.selectionList

        #[2]: Item Key Check
        if itemKey not in selList or itemKey not in selKeys: 
            return False

        #[3]: Release
        if self.multiSelect or self.singularSelect_allowRelease:
            selIdx = selKeys[itemKey]
            for selectedkey in selKeys:
                if selIdx < selKeys[selectedkey]: 
                    selKeys[selectedkey] -= 1
            if   removalType == 0: selList[itemKey]['_hlsStatus'][0] = False
            elif removalType == 1: selList[itemKey]['_hlsStatus'][1] = self.highlightColor_HOVERED
            self.updateQueue.add(itemKey)
            del selKeys[itemKey]
            selKeysList.pop(selIdx)
            if callSelectionUpdateFunction and self.selectionUpdateFunction is not None: 
                self.selectionUpdateFunction(self)
            return True
        
        #[4]: If Was Selected
        elif removalType == 1: 
            selList[itemKey]['_hlsStatus'][1] = self.highlightColor_HOVEREDSEL
            self.updateQueue.add(itemKey)
            return True
        
        #[5]: Result Return
        return False

    def clearSelected(self, callSelectionUpdateFunction = True):
        selList = self.selectionList
        for selKey, item in selList.items():
            if self.previousHoveredItemKey == selKey: item['_hlsStatus'][1] = self.highlightColor_HOVERED
            else:                                     item['_hlsStatus'][0] = False
            self.updateQueue.add(selKey)
        self.selectedKeys.clear()
        self.selectedKeysList.clear()
        if callSelectionUpdateFunction and self.selectionUpdateFunction is not None: 
            self.selectionUpdateFunction(self)

    def getSelected(self):
        return self.selectedKeysList.copy()



    #<Internal Functions>
    def __updateDisplayElements(self, resetViewPosition = True):
        #[1]: X Coordinate Display Projection Update
        if resetViewPosition:
            dProj_x0 = 0
            dProj_x1 = min(self.displayProjectionWidth_Max, self.displayTargetWidth_Max)
            self.displayProjection[0] = dProj_x0
            self.displayProjection[2] = dProj_x1

        #[2]: Y Coordinate Display Projection Update
        self.displayTargetHeight_Max = len(self.displayTargets)*self.elementHeight*self.scaler
        dpHeight_prev = self.displayProjection[3]-self.displayProjection[1]
        dpHeight_new  = min(self.displayProjectionHeight_Max, self.displayTargetHeight_Max)
        if resetViewPosition or self.displayTargetHeight_Max < self.displayProjection[3] or (dpHeight_prev != dpHeight_new): dProj_y1 = self.displayTargetHeight_Max
        else:                                                                                                                dProj_y1 = self.displayProjection[3]
        dProj_y0 = dProj_y1-dpHeight_new
        self.displayProjection[1] = dProj_y0
        self.displayProjection[3] = dProj_y1

        #[3]: Elements Camera Group Visiblity
        if self.displayTargetHeight_Max == 0:
            self.display_camGroup_elements.visible = False
        elif not self.display_camGroup_elements.visible and not self.hidden: 
            self.display_camGroup_elements.visible = True

        #[4]: View Range Update
        self.__onViewRangeUpdate()

        #[5]: Item Coordinates Update Queue
        selList  = self.selectionList
        dTargets = self.displayTargets
        eHeight  = self.elementHeight
        for itemKey, dTargetIndex in dTargets.items(): 
            selList[itemKey]['_yCoord'] = (len(self.displayTargets)-dTargetIndex-1) * eHeight
        self.updateQueue.update(dTargets)

    def __releaseHoveredItem(self):
        if self.previousHoveredItemKey is None:                   
            return
        if self.previousHoveredItemKey not in self.selectionList: 
            return
        item = self.selectionList[self.previousHoveredItemKey]
        if self.previousHoveredItemKey in self.selectedKeys:
            item['_hlsStatus'][1] = self.highlightColor_SELECTED
            if item['highlightShape'] is None: self.updateQueue.add(self.previousHoveredItemKey)
            else:                              item['highlightShape'].color = item['_hlsStatus'][1]
        else:
            item['_hlsStatus'][0] = False
            if item['highlightShape'] is None: self.updateQueue.add(self.previousHoveredItemKey)
            else:                              item['highlightShape'].visible = item['_hlsStatus'][0]
        self.previousHoveredItemKey = None

    def __pressHoveredItem(self):
        if self.previousHoveredItemKey is None: 
            return
        item = self.selectionList[self.previousHoveredItemKey]
        item['_hlsStatus'][0] = True
        item['_hlsStatus'][1] = self.highlightColor_PRESSED
        if item['highlightShape'] is None: 
            self.updateQueue.add(self.previousHoveredItemKey)
        else:
            item['highlightShape'].visible = item['_hlsStatus'][0]
            item['highlightShape'].color   = item['_hlsStatus'][1]

    def __findHoveredItem(self, relativeY):
        #[1]: Find the new hovered index and key
        yWithinDisplaySpace = relativeY+self.displayProjection[1]
        maxDelta            = self.displayProjectionHeight_Max - self.displayTargetHeight_Max
        if 0 < maxDelta: yWithinDisplaySpace -= maxDelta
        if 0 <= yWithinDisplaySpace and yWithinDisplaySpace < self.displayTargetHeight_Max: 
            indexPosition = len(self.displayTargets)-int(yWithinDisplaySpace/(self.elementHeight*self.scaler))-1
            newHoveredKey = self.displayTargetsList[indexPosition]
        else: 
            newHoveredKey = None

        #[2]: If hovered item key has not changed, return
        if newHoveredKey == self.previousHoveredItemKey: 
            return

        #[3]: Release previously hovered item
        if self.previousHoveredItemKey is not None:
            item = self.selectionList[self.previousHoveredItemKey]
            if self.previousHoveredItemKey in self.selectedKeys: item['_hlsStatus'][1] = self.highlightColor_SELECTED
            else:                                                item['_hlsStatus'][0] = False
            if item['highlightShape'] is None: 
                self.updateQueue.add(self.previousHoveredItemKey)
            else:
                if self.previousHoveredItemKey in self.selectedKeys: item['highlightShape'].color   = item['_hlsStatus'][1]
                else:                                                item['highlightShape'].visible = item['_hlsStatus'][0]

        #[4]: Highlight newly hovered item
        if newHoveredKey is not None:
            item = self.selectionList[newHoveredKey]
            item['_hlsStatus'][0] = True
            if newHoveredKey in self.selectedKeys: item['_hlsStatus'][1] = self.highlightColor_HOVEREDSEL
            else:                                  item['_hlsStatus'][1] = self.highlightColor_HOVERED
            if item['highlightShape'] is None: 
                self.updateQueue.add(newHoveredKey)
            else:
                item['highlightShape'].visible = item['_hlsStatus'][0]
                item['highlightShape'].color   = item['_hlsStatus'][1]
        self.previousHoveredItemKey = newHoveredKey

    def __selectHoveredItem(self, relativeY):
        #[1]: Find the new hovered index
        yWithinDisplaySpace = relativeY+self.displayProjection[1]
        maxDelta            = self.displayProjectionHeight_Max - self.displayTargetHeight_Max
        if 0 < maxDelta: yWithinDisplaySpace -= maxDelta
        if 0 <= yWithinDisplaySpace and yWithinDisplaySpace < self.displayTargetHeight_Max: 
            indexPosition = len(self.displayTargets)-int(yWithinDisplaySpace/(self.elementHeight*self.scaler))-1
            itemKeyOnRelease = self.displayTargetsList[indexPosition]
        else:
            itemKeyOnRelease = None

        #[2]: Compare the previous and the new hovered item, and add selection if needed
        if self.previousHoveredItemKey == itemKeyOnRelease: 
            if itemKeyOnRelease in self.selectedKeys: self.removeSelected(itemKey = itemKeyOnRelease, removalType  = 1, callSelectionUpdateFunction = True)
            else:                                     self.addSelected(itemKey    = itemKeyOnRelease, additionType = 1, callSelectionUpdateFunction = True)
            return
        
        #[3]: Release previously hovered item
        if self.previousHoveredItemKey is not None:
            item = self.selectionList[self.previousHoveredItemKey]
            if self.previousHoveredItemKey in self.selectedKeys: 
                item['_hlsStatus'][1] = self.highlightColor_SELECTED
                if item['highlightShape'] is None: self.updateQueue.add(self.previousHoveredItemKey)
                else:                              item['highlightShape'].color = item['_hlsStatus'][1]
            else:                                                  
                item['_hlsStatus'][0] = False
                if item['highlightShape'] is None: self.updateQueue.add(self.previousHoveredItemKey)
                else:                              item['highlightShape'].visible = item['_hlsStatus'][0]

        #[4]: Highlight newly hovered item
        if itemKeyOnRelease is not None:
            item = self.selectionList[itemKeyOnRelease]
            item['_hlsStatus'][0] = True
            if itemKeyOnRelease in self.selectedKeys: item['_hlsStatus'][1] = self.highlightColor_HOVEREDSEL
            else:                                     item['_hlsStatus'][1] = self.highlightColor_HOVERED
            if item['highlightShape'] is None: 
                self.updateQueue.add(itemKeyOnRelease)
            else:
                item['highlightShape'].visible = item['_hlsStatus'][0]
                item['highlightShape'].color   = item['_hlsStatus'][1]
        self.previousHoveredItemKey = itemKeyOnRelease

    def __onViewRangeUpdate(self, byScrollBar = False):
        #[1]: Display Projection X
        #---[1-1]: Scroll Bar
        if not byScrollBar: 
            self.scrollBar_H.editViewRange(viewRange = (self.displayProjection[0]/self.displayTargetWidth_Max*100, 
                                                        self.displayProjection[2]/self.displayTargetWidth_Max*100), 
                                           asInverse = False)

        #---[1-2]: Cam Group
        cg_proj_x0, cg_proj_x1 = self.displayProjection[0], self.displayProjection[2]
        maxDelta = self.displayProjectionWidth_Max-self.displayTargetWidth_Max
        if 0 < maxDelta: cg_vp_width = self.displayTargetWidth_Max
        else:            cg_vp_width = self.displayProjectionWidth_Max
        self.display_camGroup_titles.updateProjection(projection_x0   = cg_proj_x0, projection_x1 = cg_proj_x1)
        self.display_camGroup_elements.updateProjection(projection_x0 = cg_proj_x0, projection_x1 = cg_proj_x1)
        self.display_camGroup_titles.updateViewport(viewport_width    = cg_vp_width)
        self.display_camGroup_elements.updateViewport(viewport_width  = cg_vp_width)

        #[2]: Display Projection Y
        #---[2-1]: Scroll Bar
        if self.displayTargetHeight_Max == 0:
            self.scrollBar_V.editViewRange(viewRange = (0, 100), asInverse = False)
        elif not byScrollBar:
            self.scrollBar_V.editViewRange(viewRange = (self.displayProjection[1]/self.displayTargetHeight_Max*100, 
                                                        self.displayProjection[3]/self.displayTargetHeight_Max*100), 
                                           asInverse = False)
        #---[2-2]: Cam Group
        if self.displayTargetHeight_Max == 0:
            self.display_camGroup_elements.visible = False
        else:
            cg_proj_y0, cg_proj_y1 = self.displayProjection[1], self.displayProjection[3]
            maxDelta = self.displayProjectionHeight_Max-self.displayTargetHeight_Max
            if 0 < maxDelta: 
                cg_vp_y      = self.displayBox[1]*self.scaler+maxDelta
                cg_vp_height = self.displayTargetHeight_Max
            else:              
                cg_vp_y      = self.displayBox[1]*self.scaler
                cg_vp_height = self.displayProjectionHeight_Max
            self.display_camGroup_elements.updateProjection(projection_y0=cg_proj_y0, projection_y1=cg_proj_y1)
            self.display_camGroup_elements.updateViewport(viewport_y = cg_vp_y, viewport_height = cg_vp_height)
            if not self.hidden: 
                self.display_camGroup_elements.visible = True

        #Set visibilities of items
        nDisplayTargets = len(self.displayTargetsList)
        vdtIdx_new_beg = nDisplayTargets-int(self.displayProjection[3]/(self.elementHeight*self.scaler))-1
        vdtIdx_new_end = nDisplayTargets-int(self.displayProjection[1]/(self.elementHeight*self.scaler))-1
        _nEffectiveVisibleRows = (vdtIdx_new_end-vdtIdx_new_beg+1)*1
        vdtIdx_new_beg -= _nEffectiveVisibleRows
        vdtIdx_new_end += _nEffectiveVisibleRows
        if vdtIdx_new_beg < 0:                vdtIdx_new_beg = 0
        if nDisplayTargets <= vdtIdx_new_end: vdtIdx_new_end = nDisplayTargets-1
        #---Find extended indexes to show and hide
        keysToShow = []
        keysToHide = []
        if self.displayTargets_visibleIndexRange is None:
            keysToShow.extend(self.displayTargetsList[vdtIdx_new_beg:vdtIdx_new_end+1])
        else:
            vdtIdx_prev_beg, vdtIdx_prev_end = self.displayTargets_visibleIndexRange
            if vdtIdx_new_end < vdtIdx_prev_beg or vdtIdx_prev_end < vdtIdx_new_beg:
                keysToHide.extend(self.displayTargetsList[vdtIdx_prev_beg : vdtIdx_prev_end+1])
                keysToShow.extend(self.displayTargetsList[vdtIdx_new_beg : vdtIdx_new_end+1])
            else:
                if vdtIdx_prev_beg < vdtIdx_new_beg:  keysToHide.extend(self.displayTargetsList[vdtIdx_prev_beg  : vdtIdx_new_beg])
                if vdtIdx_new_end  < vdtIdx_prev_end: keysToHide.extend(self.displayTargetsList[vdtIdx_new_end+1 : vdtIdx_prev_end+1])
                if vdtIdx_new_beg  < vdtIdx_prev_beg: keysToShow.extend(self.displayTargetsList[vdtIdx_new_beg   : vdtIdx_prev_beg])
                if vdtIdx_prev_end < vdtIdx_new_end:  keysToShow.extend(self.displayTargetsList[vdtIdx_prev_end+1: vdtIdx_new_end +1])
        #---Show items that are newly visible and hide items that are no longer visible
        selList = self.selectionList
        for itemKey in keysToShow: selList[itemKey]['_rowHide'] = False
        for itemKey in keysToHide: selList[itemKey]['_rowHide'] = True
        if keysToShow or keysToHide: 
            self.updateQueue.update(keysToShow, keysToHide)

        #Update the tracker
        self.displayTargets_visibleIndexRange = (vdtIdx_new_beg, vdtIdx_new_end)
        
    def __onViewRangeUpdate_ScrollBar(self, objectInstance): 
        self.scrollBarUpdated = True


    
    #<GUIO Basics>
    def setName(self, name): 
        self.name = name

    def getName(self): 
        return self.name
    
    def isTouched(self, mouseX, mouseY): 
        return not self.hidden and self.objectHitBox.isTouched(mouseX, mouseY)
    
    def isHidden(self): 
        return self.hidden

    def on_GUIThemeUpdate(self, **kwargs): #LATER
        #Get the updated image and textStyle from the managers
        self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
        self.images['HOVERED'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED'][1])
        if (self.status == 'PRESSED'): self.frameSprite.image = self.images['HOVERED'][0]
        else:                          self.frameSprite.image = self.images[self.status][0]
        self.effectiveTextStyle = self.visualManager.getTextStyle('selectionBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        self.highlightColor_HOVERED    = self.visualManager.getFromColorTable('SELECTIONBOX_HOVERED')
        self.highlightColor_PRESSED    = self.visualManager.getFromColorTable('SELECTIONBOX_PRESSED')
        self.highlightColor_HOVEREDSEL = self.visualManager.getFromColorTable('SELECTIONBOX_HOVEREDSEL')
        self.highlightColor_SELECTED   = self.visualManager.getFromColorTable('SELECTIONBOX_SELECTED')
        #Apply the updated image and textStyle
        #---Frame
        self.frameSprite.image = self.images[self.status][0]
        #---Titles
        for _cTitle in self.columnTitles:
            for textStyleCode in self.effectiveTextStyle: _cTitle['textElement'].addTextStyle(textStyleCode, self.effectiveTextStyle[textStyleCode])
            _cTitle['textElement'].on_GUIThemeUpdate(newDefaultTextStyle = self.effectiveTextStyle['DEFAULT'])
        self.display_shapes_titleDivider.color = self.visualManager.getFromColorTable('SELECTIONBOX_TITLEDIVIDER')
        #---Selection List
        for _itemKey in self.selectionList:
            _item = self.selectionList[_itemKey]
            #Text Element
            if (_item['textElement'] is not None):
                for _cIndex in range (0, self.nColumns):
                    for textStyleCode in self.effectiveTextStyle: _item['textElement'][_cIndex].addTextStyle(textStyleCode, self.effectiveTextStyle[textStyleCode])
                    _item['textElement'][_cIndex].on_GUIThemeUpdate(newDefaultTextStyle = self.effectiveTextStyle['DEFAULT'])
            #Highlight Shape
            if (_itemKey in self.selectedKeys):
                if (_itemKey == self.previousHoveredItemKey): 
                    if (_item['highlightShape'] is not None): _item['highlightShape'].color = self.highlightColor_HOVEREDSEL
                    _item['_hlsStatus'][1] = self.highlightColor_HOVEREDSEL
                else:                                         
                    if (_item['highlightShape'] is not None): _item['highlightShape'].color = self.highlightColor_SELECTED
                    _item['_hlsStatus'][1] = self.highlightColor_SELECTED
            else:
                if (_itemKey == self.previousHoveredItemKey): 
                    if (_item['highlightShape'] is not None): _item['highlightShape'].color = self.highlightColor_HOVERED
                    _item['_hlsStatus'][1] = self.highlightColor_HOVERED
        #ScrollBar GUI Theme Update
        self.scrollBar_H.on_GUIThemeUpdate()
        self.scrollBar_V.on_GUIThemeUpdate()

    def on_LanguageUpdate(self, **kwargs): #LATER
        #Get the updated image and textStyle from the managers
        self.effectiveTextStyle = self.visualManager.getTextStyle('selectionBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle: self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        #Apply updated language font and text
        _cRange = range(0, self.nColumns)
        #---Titles
        for _cIndex in _cRange:
            _newEffectiveText = self.visualManager.extractText(self.columnTitles[_cIndex]['text'])
            self.columnTitles[_cIndex]['textElement'].on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'], newLanguageText = _newEffectiveText)
        #---Selection List
        for _itemKey in self.selectionList:
            _item = self.selectionList[_itemKey]
            if (_item['textElement'] is not None):
                for _cIndex in _cRange:
                    _newEffectiveText     = self.visualManager.extractText(_item['text'][_cIndex])
                    _newEffectiveText_len = len(_newEffectiveText)
                    _item['textElement'][_cIndex].on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'], newLanguageText = _newEffectiveText)
                    if (_item['textStyles'][_cIndex] is None): _item['textElement'][_cIndex].editTextStyle((0, _newEffectiveText_len), 'DEFAULT')
                    else:
                        for _textStyle in _item['textStyles'][_cIndex]:
                            _targetRange = _textStyle[0]
                            _targetCode  = _textStyle[1]
                            if (_targetCode in self.effectiveTextStyle): _item['textElement'][_cIndex].editTextStyle(_targetRange, _targetCode)
                            else:                                        _item['textElement'][_cIndex].editTextStyle(_targetRange, 'DEFAULT')
        
    def getGroupRequirement(): 
        return 4
#GUIO - 'selectionBox_typeC' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
