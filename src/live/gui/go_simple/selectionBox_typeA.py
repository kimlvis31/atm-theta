from gui.go_base import advanced_pyglet_groups, hit_boxes, text_control
from .scrollBar_typeA import scrollBar_typeA

import time
import pyglet

#GUIO - 'selectionBox_typeA' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class selectionBox_typeA:
    def __init__(self, **kwargs):
        #Default Graphics Parameters
        self.scaler = kwargs['scaler']; self.batch = kwargs['batch']
        
        groupOrder = kwargs.get('groupOrder', None)
        if (groupOrder == None):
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
        
        self.imageManager  = kwargs['imageManager']
        self.audioManager  = kwargs['audioManager']
        self.visualManager = kwargs['visualManager']
        
        self.name = kwargs.get('name', None)
        self.xPos = kwargs.get('xPos', 0); self.yPos = kwargs.get('yPos', 0)
        self.width = kwargs.get('width', 0); self.height = kwargs.get('height', 0)
        self.style = kwargs.get('style', 'styleA')

        self.fontSize = int(kwargs.get('fontSize', 100)*self.scaler)
        self.textStyle = kwargs.get('textStyle', 'default')
        self.effectiveTextStyle = self.visualManager.getTextStyle('selectionBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize

        self.scrollBarWidth = 100
        self.internalGOffset = 50
        self.elementWidth  = self.width - self.scrollBarWidth - self.internalGOffset*3
        self.elementHeight = kwargs.get("elementHeight", 250)
        
        self.objectHitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)

        self.displayBox = (self.xPos+self.internalGOffset, self.yPos+self.internalGOffset, self.elementWidth, self.height-self.internalGOffset*2)
        self.displayBox_hitBox = hit_boxes.hitBox_Rectangular(self.displayBox[0], self.displayBox[1], self.displayBox[2], self.displayBox[3])
        
        
        #Functional Object Parameters
        self.hoverFunction       = kwargs.get('hoverFunction',       None)
        self.hoverEscapeFunction = kwargs.get('hoverEscapeFunction', None)
        self.pressFunction       = kwargs.get('pressFunction',       None)
        self.releaseFunction     = kwargs.get('releaseFunction',     None)
        self.selectionUpdateFunction = kwargs.get('selectionUpdateFunction', None)
        
        self.frameRadius = kwargs.get('frameRadius', 10)
        self.images = {'DEFAULT':      self.imageManager.getImageByCode("selectionBox_typeA_"+self.style+"_DEFAULT",      self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.frameRadius)),
                       'HOVERED':      self.imageManager.getImageByCode("selectionBox_typeA_"+self.style+"_HOVERED",      self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.frameRadius)),
                       'INACTIVEMASK': self.imageManager.getImageByCode("selectionBox_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.frameRadius))}

        self.frameSprite  = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0],      batch = self.batch, group = self.group_0)
        self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_4); self.inactiveMask.visible = False
        
        #The scrollbar will use groupOrder (group_1 ~~~ group_4)
        if (groupOrder == None):
            self.scrollBar = scrollBar_typeA(scaler = self.scaler, batch = self.batch, imageManager = self.imageManager, audioManager = self.audioManager, visualManager = self.visualManager, 
                                             xPos=self.xPos+self.width-self.internalGOffset-self.scrollBarWidth, yPos=self.yPos+self.internalGOffset, width=self.height-self.internalGOffset*2, height=self.scrollBarWidth, 
                                             align = 'vertical', style="styleA", group_0 = self.group_1, group_1 = self.group_2, group_2 = self.group_3, viewRangeUpdateFunction = self.__onViewRangeUpdate_ScrollBar)
        else:
            self.scrollBar = scrollBar_typeA(scaler = self.scaler, batch = self.batch, imageManager = self.imageManager, audioManager = self.audioManager, visualManager = self.visualManager, 
                                             xPos=self.xPos+self.width-self.internalGOffset-self.scrollBarWidth, yPos=self.yPos+self.internalGOffset, width=self.height-self.internalGOffset*2, height=self.scrollBarWidth, 
                                             align = 'vertical', style="styleA", groupOrder=self.groupOrder+1, viewRangeUpdateFunction = self.__onViewRangeUpdate_ScrollBar)

        self.highlightColor_HOVERED    = self.visualManager.getFromColorTable('SELECTIONBOX_HOVERED')
        self.highlightColor_PRESSED    = self.visualManager.getFromColorTable('SELECTIONBOX_PRESSED')
        self.highlightColor_HOVEREDSEL = self.visualManager.getFromColorTable('SELECTIONBOX_HOVEREDSEL')
        self.highlightColor_SELECTED   = self.visualManager.getFromColorTable('SELECTIONBOX_SELECTED')
        
        self.displayProjectionHeight_Max = (self.height-self.internalGOffset*2)*self.scaler
        self.displayTargetHeight_Max = 0
        self.displayProjection = [0, self.displayTargetHeight_Max]

        if (groupOrder == None):
            self.display_camGroup = advanced_pyglet_groups.cameraGroup(window = kwargs['windowInstance'], order = self.groupOrder+1, parentCameraGroup = self.group_0,
                                                                                  viewport_x = (self.xPos+self.internalGOffset)*self.scaler, viewport_y = (self.yPos+self.internalGOffset)*self.scaler, viewport_width = self.elementWidth*self.scaler, viewport_height = (self.height-self.internalGOffset*2)*self.scaler,
                                                                                  projection_x0 = 0, projection_x1 = self.elementWidth*self.scaler, projection_y0 = 0, projection_y1 = 1)
        else:
            self.display_camGroup = advanced_pyglet_groups.cameraGroup(window = kwargs['windowInstance'], order = self.groupOrder+1,
                                                                                  viewport_x = (self.xPos+self.internalGOffset)*self.scaler, viewport_y = (self.yPos+self.internalGOffset)*self.scaler, viewport_width = self.elementWidth*self.scaler, viewport_height = (self.height-self.internalGOffset*2)*self.scaler,
                                                                                  projection_x0 = 0, projection_x1 = self.elementWidth*self.scaler, projection_y0 = 0, projection_y1 = 1)


        #Selection Dict
        #[Key]: Item ID
        #[Value][0]: Display Text
        #[Value][1]: Text Style (List of tuples [0]: targetRange, [1]: styleCode)
        #[Value][2]: Text Element SL
        #[Value][3]: Highlight Shape
        self.selectionList = dict()
        self.selectedKeys     = dict()
        self.selectedKeysList = list()
        self.displayTargets     = dict()
        self.displayTargetsList = list()
        self.displayTargets_visibleIndexRange = None
        self.displayTargets_coordinateUpdateQueue = list()
        self.displayTargets_coordinateUpdateProcessTimeLimit_ns = 10e6
        self.showIndex                   = kwargs.get("showIndex",                   False)
        self.multiSelect                 = kwargs.get("multiSelect",                 False)
        self.singularSelect_allowRelease = kwargs.get("singularSelect_allowRelease", True)

        #User Interaction Control
        self.interactionHandler_lastProcessed_ns   = 0
        self.interactionHandler_processInterval_ns = 10*1e6 #10ms
        
        self.mouseScrollDY = 0
        self.mouseScroll_lastRelY = None
        self.previousHoveredItemKey = None
        
        self.scrollBarUpdated = False

        #Object Status Control
        self.status = "DEFAULT"
        self.hidden = False; self.deactivated = False

        #Post-Initialization Action
        self.__updateDisplayElements()

    def process(self, t_elapsed_ns):
        interactionProcessed = False
        if ((self.interactionHandler_processInterval_ns <= time.perf_counter_ns() - self.interactionHandler_lastProcessed_ns)):
            #Mouse Scroll Interpreation
            if (self.mouseScrollDY != 0):
                #ViewRange Update
                projectionDelta = round(self.mouseScrollDY*self.elementHeight/4*self.scaler, 1)
                newDisplayProjection = [self.displayProjection[0]+projectionDelta, self.displayProjection[1]+projectionDelta]
                belowZeroDelta = -newDisplayProjection[0]
                aboveMaxDelta  = newDisplayProjection[1] - self.displayTargetHeight_Max
                if (0 < belowZeroDelta): newDisplayProjection = [0,                                     newDisplayProjection[1]+belowZeroDelta]
                if (0 < aboveMaxDelta):  newDisplayProjection = [newDisplayProjection[0]-aboveMaxDelta, self.displayTargetHeight_Max]
                if (self.displayProjection != newDisplayProjection):
                    self.displayProjection = newDisplayProjection
                    self.__onViewRangeUpdate(byScrollBar=False)

                #Item Hover Target Computation
                self.__findHoveredItem(self.mouseScroll_lastRelY)
                self.mouseScrollDY = 0
                interactionProcessed = True

            #Scrollbar Update Interpreation
            if (self.scrollBarUpdated == True):
                #Update the viewRange accordingly with the scrollbar
                viewRange_sb = self.scrollBar.getViewRange(asInverse = False)
                self.displayProjection[0] = viewRange_sb[0]/100*self.displayTargetHeight_Max
                self.displayProjection[1] = viewRange_sb[1]/100*self.displayTargetHeight_Max
                self.__onViewRangeUpdate(byScrollBar=True)
                self.scrollBarUpdated = False
                interactionProcessed = True

            #Update Timer
            self.interactionHandler_lastProcessed_ns = time.perf_counter_ns()

        if ((interactionProcessed == False) and (0 <len(self.displayTargets_coordinateUpdateQueue))):
            timer_beg = time.perf_counter_ns()
            while (0 <len(self.displayTargets_coordinateUpdateQueue)):
                oldestQueue = self.displayTargets_coordinateUpdateQueue.pop(0)
                self.selectionList[oldestQueue[0]]['textElement'].moveTo(y = oldestQueue[1])
                self.selectionList[oldestQueue[0]]['highlightShape'].y = oldestQueue[1]*self.scaler
                #Check elapsed time and escape if needed
                if (self.displayTargets_coordinateUpdateProcessTimeLimit_ns <= time.perf_counter_ns() - timer_beg): break

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        if eType == "HOVERENTERED":
            self.status = "HOVERED"
            if active:
                self.audioManager.playAudioByCode('selectionBox_typeA_HOVERED_A')
                self.frameSprite.image = self.images[self.status][0]
                if self.hoverFunction: self.hoverFunction(self)

        elif eType == "HOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                self.frameSprite.image = self.images[self.status][0]
                self.__releaseHoveredItem()
                if self.scrollBar.status == 'HOVERED': self.scrollBar.handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']})

        elif eType == "PRESSED":
            if active:
                if self.scrollBar.isTouched(event['x'], event['y']):
                    self.scrollBar.handleMouseEvent(event)
                else:
                    self.audioManager.playAudioByCode('selectionBox_typeA_PRESSED_A')
                    self.status = "PRESSED"
                    if self.pressFunction: self.pressFunction(self)
                    self.__pressHoveredItem()

        elif eType == "RELEASED":
            if active:
                if self.scrollBar.status == 'PRESSED':
                    self.scrollBar.handleMouseEvent(event)
                elif self.status == "PRESSED":
                    self.audioManager.playAudioByCode('selectionBox_typeA_RELEASED_A')
                    self.status = "HOVERED"
                    self.frameSprite.image = self.images[self.status][0]
                    if self.displayBox_hitBox.isTouched(event['x'], event['y']): self.__selectHoveredItem(relativeY=(event['y']-self.displayBox[1])*self.scaler)
                    else:                                                         self.__releaseHoveredItem()

        elif eType == "MOVED":
            if active:
                if self.scrollBar.status == 'HOVERED':
                    if not self.scrollBar.isTouched(event['x'], event['y']): self.scrollBar.handleMouseEvent({'eType': "HOVERESCAPED", 'x': event['x'], 'y': event['y']})
                else:
                    if self.scrollBar.isTouched(event['x'], event['y']): self.scrollBar.handleMouseEvent({'eType': "HOVERENTERED", 'x': event['x'], 'y': event['y']})
                if self.displayBox_hitBox.isTouched(event['x'], event['y']): self.__findHoveredItem(relativeY=(event['y']-self.displayBox[1])*self.scaler)
                else:                                                         self.__releaseHoveredItem()

        elif eType == "DRAGGED":
            if active:
                if self.scrollBar.status == 'PRESSED': self.scrollBar.handleMouseEvent(event)

        elif eType == "SCROLLED":
            if active:
                if self.displayBox_hitBox.isTouched(event['x'], event['y']):
                    self.mouseScrollDY += event['scroll_y']
                    self.mouseScroll_lastRelY = (event['y']-self.displayBox[1])*self.scaler

    def handleKeyEvent(self, event): 
        pass

    def show(self):
        self.hidden = False
        self.frameSprite.visible = True
        self.display_camGroup.show()
        self.scrollBar.show()
        if (self.deactivated == True): self.inactiveMask.visible = True

    def hide(self):
        self.hidden = True
        self.frameSprite.visible = False
        self.display_camGroup.hide()
        self.scrollBar.hide()
        self.inactiveMask.visible = False
        self.__releaseHoveredItem()

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y
        self.frameSprite.position  = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
        self.inactiveMask.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.inactiveMask.z)
        self.objectHitBox.reposition(xPos = self.xPos, yPos = self.yPos)
        self.scrollBar.moveTo(x = self.xPos+self.width-self.internalGOffset-self.scrollBarWidth, y = self.yPos+self.internalGOffset)
        self.displayBox = (self.xPos+self.internalGOffset, self.yPos+self.internalGOffset, self.elementWidth, self.height-self.internalGOffset*2)
        self.displayBox_hitBox.reposition(xPos = self.displayBox[0], yPos = self.displayBox[1])
        self.display_camGroup.updateViewport(viewport_x=(self.xPos+self.internalGOffset)*self.scaler, viewport_y=(self.yPos+self.internalGOffset)*self.scaler)

    def resize(self, width, height):
        self.width = width; self.height = height
        self.elementWidth  = self.width - self.scrollBarWidth - self.internalGOffset*3
        self.displayProjectionHeight_Max = (self.height-self.internalGOffset*2)*self.scaler

        self.objectHitBox.resize(width = self.width, height = self.height)
        self.displayBox = (self.xPos+self.internalGOffset, self.yPos+self.internalGOffset, self.elementWidth, self.height-self.internalGOffset*2)
        self.displayBox_hitBox.resize(width = self.displayBox[2], height = self.displayBox[3])

        self.images['DEFAULT']      = self.imageManager.getImageByCode("selectionBox_typeA_"+self.style+"_DEFAULT",      self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.frameRadius))
        self.images['HOVERED']      = self.imageManager.getImageByCode("selectionBox_typeA_"+self.style+"_HOVERED",      self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.frameRadius))
        self.images['INACTIVEMASK'] = self.imageManager.getImageByCode("selectionBox_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.frameRadius))
        self.frameSprite.image  = self.images[self.status][0]
        self.inactiveMask.image = self.images['INACTIVEMASK'][0]

        self.scrollBar.resize(self.height-self.internalGOffset*2, self.scrollBar.height)
        self.scrollBar.moveTo(x = self.xPos+self.width-self.internalGOffset-self.scrollBarWidth, y = self.scrollBar.yPos)
        
        for itemKey in self.selectionList: 
            self.selectionList[itemKey]['textElement'].changeSize(width = self.elementWidth)
            self.selectionList[itemKey]['highlightShape'].width = self.elementWidth*self.scaler
            
        self.display_camGroup.updateViewport(viewport_width = self.elementWidth*self.scaler, viewport_height = (self.height-self.internalGOffset*2)*self.scaler)
        self.display_camGroup.updateProjection(projection_x1 = self.elementWidth*self.scaler)
        self.__updateDisplayElements()

    def activate(self):
        self.deactivated = False
        self.inactiveMask.visible = False
        self.frameSprite.image = self.images[self.status][0]

    def deactivate(self):
        self.deactivated = True
        if (self.hidden == False): self.inactiveMask.visible = True

    def addTextStyle(self, textStyleCode, textStyle):
        self.effectiveTextStyle[textStyleCode] = textStyle.copy()
        self.effectiveTextStyle[textStyleCode]['font_size'] = self.fontSize
        for itemKey in self.selectionList: self.selectionList[itemKey]['textElement'].addTextStyle(textStyleCode, self.effectiveTextStyle[textStyleCode])
            


    #<Selection List Control>
    def setSelectionList(self, selectionList, displayTargets = None, keepSelected = False, callSelectionUpdateFunction = True):
        #If Selected Keys are to be conserved, save a copy of the previsouly selected keys list
        if (keepSelected == True): previouslySelectedKeysList = self.selectedKeysList.copy()

        #Initialize SelectionList and Display Control Variables
        self.clearSelectionList(callSelectionUpdateFunction = False)
        self.previousHoveredItemKey = None

        #Add Selection List
        if (0 < len(selectionList)):
            listType = type(selectionList)
            if (listType == list):
                for index, item in enumerate(selectionList):
                    self.selectionList[index] = {'text': item,
                                                 'textStyles': None,
                                                 'textAnchor': 'CENTER',
                                                 'textElement': text_control.textObject_SL(scaler = self.scaler, batch = self.batch, group = self.display_camGroup, text = "", defaultTextStyle = self.effectiveTextStyle['DEFAULT'], auxillaryTextStyles = self.effectiveTextStyle,
                                                                                                       xPos = 0, yPos = 0, width = self.elementWidth, height = self.elementHeight, showElementBox = False, anchor = 'CENTER'),
                                                 'highlightShape': pyglet.shapes.Rectangle(x = 0, y = 0, width = self.elementWidth*self.scaler, height = self.elementHeight*self.scaler, batch = self.batch, group = self.display_camGroup, color = self.highlightColor_HOVERED),
                                                 'index': index}
                    self.selectionList[index]['textElement'].hide()
                    self.selectionList[index]['highlightShape'].visible = False

            elif (listType == dict):
                for index, itemKey in enumerate(selectionList):
                    self.selectionList[itemKey] = {'text': selectionList[itemKey]['text'],
                                                   'textStyles': selectionList[itemKey].get('textStyles', None),
                                                   'textAnchor': selectionList[itemKey].get('textAnchor', 'CENTER'),
                                                   'textElement': text_control.textObject_SL(scaler = self.scaler, batch = self.batch, group = self.display_camGroup, text = "", defaultTextStyle = self.effectiveTextStyle['DEFAULT'], auxillaryTextStyles = self.effectiveTextStyle,
                                                                                                         xPos = 0, yPos = 0, width = self.elementWidth, height = self.elementHeight, showElementBox = False, anchor = selectionList[itemKey].get('textAnchor', 'CENTER')),
                                                   'highlightShape': pyglet.shapes.Rectangle(x = 0, y = 0, width = self.elementWidth*self.scaler, height = self.elementHeight*self.scaler, batch = self.batch, group = self.display_camGroup, color = self.highlightColor_HOVERED),
                                                   'index': index}
                    self.selectionList[itemKey]['textElement'].hide()
                    self.selectionList[itemKey]['highlightShape'].visible = False
                    
        #Add back selected items that are still existing
        if (keepSelected == True):
            previouslySelectedKeysList_stillExisting = [itemKey for itemKey in previouslySelectedKeysList if itemKey in self.selectionList]
            for index, itemKey in enumerate(previouslySelectedKeysList_stillExisting): 
                self.selectedKeys[itemKey] = index
                self.selectedKeysList.append(itemKey)
                self.selectionList[itemKey]['highlightShape'].color = self.highlightColor_SELECTED

        #Post SelectionList Update Actions
        if (displayTargets == None): self.__updateDisplayElements()
        else:                        self.setDisplayTargets(displayTargets)
        self.__updateTextElementTexts()


        #Call Selection Update Function if needed
        if ((callSelectionUpdateFunction == True) and (self.selectionUpdateFunction != None)): self.selectionUpdateFunction(self)

    def clearSelectionList(self, callSelectionUpdateFunction = True):
        #Initialize SelectionList and Display Control Variables
        self.displayTargetHeight_Max = 0
        self.displayProjection = [0, self.displayTargetHeight_Max]

        for itemKey in self.selectionList: self.selectionList[itemKey]['textElement'].delete()
        self.selectionList.clear()
        self.selectedKeys.clear()
        self.selectedKeysList.clear()
        self.displayTargets.clear()
        self.displayTargetsList.clear()
        self.displayTargets_visibleIndexRange = None
        self.displayTargets_coordinateUpdateQueue.clear()

        self.__onViewRangeUpdate()

        #Call Selection Update Function if needed
        if ((callSelectionUpdateFunction == True) and (self.selectionUpdateFunction != None)): self.selectionUpdateFunction(self)

    def editSelectionListItem(self, itemKey, item):
        if (itemKey in self.selectionList):
            updateText       = False
            updateTextStyles = False
            updateTextAnchor = False
            if (('text' in item)       and (item['text']       != self.selectionList[itemKey]['text'])):       self.selectionList[itemKey]['text'] = item['text'];             updateText = True; updateTextStyles = True
            if (('textStyles' in item) and (item['textStyles'] != self.selectionList[itemKey]['textStyles'])): self.selectionList[itemKey]['textStyles'] = item['textStyles']; updateTextStyles = True
            if (('textAnchor' in item) and (item['textAnchor'] != self.selectionList[itemKey]['textAnchor'])): self.selectionList[itemKey]['text'] = item['textAnchor'];       updateTextAnchor = True

            if (updateTextAnchor == True): self.selectionList[itemKey]['textElement'].setAnchor(item['textAnchor'])
            
            if (self.showIndex == True):
                nSelectionList = len(self.selectionList)
                indexStr = "[{:d} / {:d}] ".format(self.selectionList[itemKey]['index']+1, nSelectionList)
                effectiveText = indexStr + self.visualManager.extractText(self.selectionList[itemKey]['text'])
                if (updateText == True): self.selectionList[itemKey]['textElement'].setText(effectiveText)
                if (updateTextStyles == True):
                    if (self.selectionList[itemKey]['textStyles'] == None): self.selectionList[itemKey]['textElement'].editTextStyle((0, len(effectiveText)), 'DEFAULT')
                    else:
                        self.selectionList[itemKey]['textElement'].editTextStyle((0, len(indexStr)-1), 'DEFAULT')
                        for textStyle in self.selectionList[itemKey]['textStyles']:
                            targetRange = (textStyle[0][0]+len(indexStr), textStyle[0][1]+len(indexStr))
                            targetCode  = textStyle[1]
                            if (targetCode in self.effectiveTextStyle): self.selectionList[itemKey]['textElement'].editTextStyle(targetRange, targetCode)
                            else:                                       self.selectionList[itemKey]['textElement'].editTextStyle(targetRange, 'DEFAULT')
            else:
                effectiveText = self.visualManager.extractText(self.selectionList[itemKey]['text'])
                if (updateText == True): self.selectionList[itemKey]['textElement'].setText(effectiveText)
                if (updateTextStyles == True):
                    if (self.selectionList[itemKey]['textStyles'] == None): self.selectionList[itemKey]['textElement'].editTextStyle((0, len(effectiveText)), 'DEFAULT')
                    else:
                        for textStyle in self.selectionList[itemKey]['textStyles']:
                            targetRange = textStyle[0]
                            targetCode  = textStyle[1]
                            if (targetCode in self.effectiveTextStyle): self.selectionList[itemKey]['textElement'].editTextStyle(targetRange, targetCode)
                            else:                                       self.selectionList[itemKey]['textElement'].editTextStyle(targetRange, 'DEFAULT')
                
        
                
    def getSelectionListItemInfo(self, itemKey):
        if (itemKey in self.selectionList): 
            return {'text':          self.selectionList[itemKey]['text'],
                    'effectiveText': self.selectionList[itemKey]['textElement'].getText(),
                    'textStyles':    self.selectionList[itemKey]['textStyles'], 
                    'textAnchor':    self.selectionList[itemKey]['textAnchor'], 
                    'isSelected':    itemKey in self.selectedKeys}
        else: return None

    def getSelectionList(self):
        returnDict = dict()
        for itemKey in self.selectionList:
            returnDict[itemKey] = {'text':          self.selectionList[itemKey]['text'],
                                   'effectiveText': self.selectionList[itemKey]['textElement'].getText(),
                                   'textStyles':    self.selectionList[itemKey]['textStyles'], 
                                   'textAnchor':    self.selectionList[itemKey]['textAnchor'],
                                   'index':         self.selectionList[itemKey]['index'], 
                                   'isSelected':    itemKey in self.selectedKeys}
        return returnDict

    def getSelectionListKeys(self):
        return list(self.selectionList.keys())


    #<Display Target Control>
    def setDisplayTargets(self, displayTargets):
        #Hide all items
        for itemKey in self.displayTargets:
            if (self.selectionList[itemKey]['textElement'].isHidden() == False): self.selectionList[itemKey]['textElement'].hide()
            if (self.selectionList[itemKey]['highlightShape'].visible == True): self.selectionList[itemKey]['highlightShape'].visible = False
        self.displayTargets_visibleIndexRange = None

        #Set display targets
        self.displayTargets.clear()
        self.displayTargetsList.clear()
        if (displayTargets == 'all'):
            for index, selectionListKey in enumerate(self.selectionList):
                self.displayTargets[selectionListKey] = index
                self.displayTargetsList.append(selectionListKey)
        else:
            for index, targetKey in enumerate(displayTargets): 
                self.displayTargets[targetKey] = index
                self.displayTargetsList.append(targetKey)

        #Update Display Elements
        self.__updateDisplayElements()





    #<Selected Items Control>
    def addSelected(self, itemKey, additionType = 0, callSelectionUpdateFunction = True):
        if (itemKey in self.selectionList):
            if (self.multiSelect == False): self.clearSelected()
            self.selectedKeys[itemKey] = len(self.selectedKeys)
            self.selectedKeysList.append(itemKey)
            if (itemKey in self.displayTargets): self.selectionList[itemKey]['highlightShape'].visible = True
            if   (additionType == 0): self.selectionList[itemKey]['highlightShape'].color = self.highlightColor_SELECTED
            elif (additionType == 1): self.selectionList[itemKey]['highlightShape'].color = self.highlightColor_HOVEREDSEL
            if ((callSelectionUpdateFunction == True) and (self.selectionUpdateFunction != None)): self.selectionUpdateFunction(self)
            return True
        return False


    def removeSelected(self, itemKey, removalType = 0, callSelectionUpdateFunction = True):
        if ((itemKey in self.selectionList) and (itemKey in self.selectedKeys)):
            if not((self.multiSelect == False) and (self.singularSelect_allowRelease == False)):
                selectionIndex = self.selectedKeys[itemKey]
                for selectedkey in self.selectedKeys:
                    if (selectionIndex < self.selectedKeys[selectedkey]): self.selectedKeys[selectedkey] -= 1
                if   (removalType == 0): self.selectionList[itemKey]['highlightShape'].visible = False
                elif (removalType == 1): self.selectionList[itemKey]['highlightShape'].color = self.highlightColor_HOVERED
                del self.selectedKeys[itemKey]
                self.selectedKeysList.pop(selectionIndex)
                if ((callSelectionUpdateFunction == True) and (self.selectionUpdateFunction != None)): self.selectionUpdateFunction(self)
                return True
            elif (removalType == 1): self.selectionList[itemKey]['highlightShape'].color = self.highlightColor_HOVEREDSEL
        return False


    def clearSelected(self):
        for selectedkey in self.selectedKeys:
            if (self.previousHoveredItemKey == selectedkey): self.selectionList[selectedkey]['highlightShape'].color = self.highlightColor_HOVERED
            else:                                            self.selectionList[selectedkey]['highlightShape'].visible = False
        self.selectedKeys.clear()
        self.selectedKeysList.clear()



    def getSelected(self):
        return self.selectedKeysList.copy()





    #<Internal Functions>
    def __updateTextElementTexts(self):
        if (self.showIndex == True):
            nSelectionList = len(self.selectionList)
            for index, itemKey in enumerate(self.selectionList):
                indexStr = "[{:d} / {:d}] ".format(index+1, nSelectionList)
                effectiveText = indexStr + self.visualManager.extractText(self.selectionList[itemKey]['text'])
                self.selectionList[itemKey]['textElement'].setText(effectiveText)
                if (self.selectionList[itemKey]['textStyles'] == None): self.selectionList[itemKey]['textElement'].editTextStyle((0, len(effectiveText)), 'DEFAULT')
                else:
                    self.selectionList[itemKey]['textElement'].editTextStyle((0, len(indexStr)), 'DEFAULT')
                    for textStyle in self.selectionList[itemKey]['textStyles']:
                        targetRange = (textStyle[0][0]+len(indexStr), textStyle[0][1]+len(indexStr))
                        targetCode  = textStyle[1]
                        if (targetCode in self.effectiveTextStyle): self.selectionList[itemKey]['textElement'].editTextStyle(targetRange, targetCode)
                        else:                                       self.selectionList[itemKey]['textElement'].editTextStyle(targetRange, 'DEFAULT')
        else:
            for itemKey in self.selectionList:
                effectiveText = self.visualManager.extractText(self.selectionList[itemKey]['text'])
                self.selectionList[itemKey]['textElement'].setText(effectiveText)
                if (self.selectionList[itemKey]['textStyles'] == None): self.selectionList[itemKey]['textElement'].editTextStyle((0, len(effectiveText)), 'DEFAULT')
                else:
                    for textStyle in self.selectionList[itemKey]['textStyles']:
                        targetRange = textStyle[0]
                        targetCode  = textStyle[1]
                        if (targetCode in self.effectiveTextStyle): self.selectionList[itemKey]['textElement'].editTextStyle(targetRange, targetCode)
                        else:                                       self.selectionList[itemKey]['textElement'].editTextStyle(targetRange, 'DEFAULT')



    def __updateDisplayElements(self):
        self.displayTargets_coordinateUpdateQueue.clear()
        nDisplayTargetsLen = len(self.displayTargets)
        if (0 < nDisplayTargetsLen):
            #Display Projection Update
            self.displayTargetHeight_Max = len(self.displayTargets)*self.elementHeight*self.scaler
            if (self.displayProjectionHeight_Max < self.displayTargetHeight_Max): self.displayProjection = [self.displayTargetHeight_Max-self.displayProjectionHeight_Max, self.displayTargetHeight_Max]
            else:                                                                 self.displayProjection = [0,                                                             self.displayTargetHeight_Max]
            if ((self.display_camGroup.visible == False) and (self.hidden == False)): self.display_camGroup.visible = True
            self.__onViewRangeUpdate()
            
            #Item Coordinate Update
            for selectionItemKey in self.selectionList:
                if (selectionItemKey in self.displayTargets):
                    displayTargetIndex = self.displayTargets[selectionItemKey]
                    if ((self.displayTargets_visibleIndexRange[0] <= displayTargetIndex) and (displayTargetIndex <= self.displayTargets_visibleIndexRange[1])):
                        newYCoord = (nDisplayTargetsLen-displayTargetIndex-1)*self.elementHeight
                        self.selectionList[selectionItemKey]['textElement'].moveTo(y = newYCoord)
                        self.selectionList[selectionItemKey]['highlightShape'].y = newYCoord*self.scaler
                    else:
                        newYCoord = (nDisplayTargetsLen-displayTargetIndex-1)*self.elementHeight
                        self.displayTargets_coordinateUpdateQueue.append((selectionItemKey, newYCoord))
        else:
            self.displayTargetHeight_Max = 0
            self.scrollBar.editViewRange((0, 100), asInverse = False)
            if (self.display_camGroup.visible == True): self.display_camGroup.visible = False



    def __releaseHoveredItem(self):
        if (self.previousHoveredItemKey != None):
            if (self.previousHoveredItemKey in self.selectedKeys): self.selectionList[self.previousHoveredItemKey]['highlightShape'].color = self.highlightColor_SELECTED
            else:                                                  self.selectionList[self.previousHoveredItemKey]['highlightShape'].visible = False
            self.previousHoveredItemKey = None



    def __pressHoveredItem(self):
        if (self.previousHoveredItemKey != None):
            if (self.selectionList[self.previousHoveredItemKey]['highlightShape'].visible == False):                     self.selectionList[self.previousHoveredItemKey]['highlightShape'].visible = True
            if (self.selectionList[self.previousHoveredItemKey]['highlightShape'].color != self.highlightColor_PRESSED): self.selectionList[self.previousHoveredItemKey]['highlightShape'].color = self.highlightColor_PRESSED



    def __findHoveredItem(self, relativeY):
        #Find the new hovered index
        maxDelta = self.displayProjectionHeight_Max - self.displayTargetHeight_Max
        if (0 < maxDelta): yWithinDisplaySpace = relativeY+self.displayProjection[0]-maxDelta
        else:              yWithinDisplaySpace = relativeY+self.displayProjection[0]
        if ((0 <= yWithinDisplaySpace) and (yWithinDisplaySpace < self.displayTargetHeight_Max)): indexPosition = len(self.displayTargets)-int(yWithinDisplaySpace/(self.elementHeight*self.scaler))-1
        else:                                                                                     indexPosition = None

        #Find the new hovered key
        if (indexPosition == None): newHoveredKey = None
        else:                       newHoveredKey = self.displayTargetsList[indexPosition]

        #Compare the previous and the new hovered item, and update the highlighters
        if (newHoveredKey != self.previousHoveredItemKey):
            #Release previously hovered item
            if (self.previousHoveredItemKey != None):
                if (self.previousHoveredItemKey in self.selectedKeys): self.selectionList[self.previousHoveredItemKey]['highlightShape'].color = self.highlightColor_SELECTED
                else:                                                  self.selectionList[self.previousHoveredItemKey]['highlightShape'].visible = False

            #Highlight newly hovered item
            if (newHoveredKey != None):
                if (newHoveredKey in self.selectedKeys): 
                    if (self.selectionList[newHoveredKey]['highlightShape'].color != self.highlightColor_HOVEREDSEL): self.selectionList[newHoveredKey]['highlightShape'].color = self.highlightColor_HOVEREDSEL
                    self.selectionList[newHoveredKey]['highlightShape'].visible = True
                else:
                    if (self.selectionList[newHoveredKey]['highlightShape'].color != self.highlightColor_HOVERED): self.selectionList[newHoveredKey]['highlightShape'].color = self.highlightColor_HOVERED
                    self.selectionList[newHoveredKey]['highlightShape'].visible = True

            self.previousHoveredItemKey = newHoveredKey



    def __selectHoveredItem(self, relativeY):
        #Find the new hovered index
        maxDelta = self.displayProjectionHeight_Max - self.displayTargetHeight_Max
        if (0 < maxDelta): yWithinDisplaySpace = relativeY+self.displayProjection[0]-maxDelta
        else:              yWithinDisplaySpace = relativeY+self.displayProjection[0]
        if ((0 <= yWithinDisplaySpace) and (yWithinDisplaySpace < self.displayTargetHeight_Max)): indexPosition = len(self.displayTargets)-int(yWithinDisplaySpace/(self.elementHeight*self.scaler))-1
        else:                                                                                     indexPosition = None

        #Find the new hovered key
        if (indexPosition == None): itemKeyOnRelease = None
        else:                       itemKeyOnRelease = self.displayTargetsList[indexPosition]

        #Compare the previous and the new hovered item, and add selection if needed
        if (self.previousHoveredItemKey == itemKeyOnRelease): 
            if (itemKeyOnRelease in self.selectedKeys): self.removeSelected(itemKey = itemKeyOnRelease, removalType= 1, callSelectionUpdateFunction = True)
            else:                                       self.addSelected(itemKey = itemKeyOnRelease, additionType = 1, callSelectionUpdateFunction = True)
        else:
            #Release previously hovered item
            if (self.previousHoveredItemKey != None):
                if (self.previousHoveredItemKey in self.selectedKeys): self.selectionList[self.previousHoveredItemKey]['highlightShape'].color = self.highlightColor_SELECTED
                else:                                                  self.selectionList[self.previousHoveredItemKey]['highlightShape'].visible = False
            #Highlight newly hovered item
            if (itemKeyOnRelease != None):
                if (itemKeyOnRelease in self.selectedKeys): 
                    if (self.selectionList[itemKeyOnRelease]['highlightShape'].color != self.highlightColor_HOVEREDSEL): self.selectionList[itemKeyOnRelease]['highlightShape'].color = self.highlightColor_HOVEREDSEL
                    self.selectionList[itemKeyOnRelease]['highlightShape'].visible = True
                else:
                    if (self.selectionList[itemKeyOnRelease]['highlightShape'].color != self.highlightColor_HOVERED): self.selectionList[itemKeyOnRelease]['highlightShape'].color = self.highlightColor_HOVERED
                    self.selectionList[itemKeyOnRelease]['highlightShape'].visible = True
            self.previousHoveredItemKey = itemKeyOnRelease



    def __onViewRangeUpdate(self, byScrollBar = False):
        #Edit the camera group projection and viewport
        if (self.displayTargetHeight_Max == 0):
            self.scrollBar.editViewRange((0, 100), asInverse = False)
            self.display_camGroup.visible = False
        else:
            if (byScrollBar == False): self.scrollBar.editViewRange((self.displayProjection[0]/self.displayTargetHeight_Max*100, self.displayProjection[1]/self.displayTargetHeight_Max*100), asInverse = False)
            self.display_camGroup.updateProjection(projection_y0=self.displayProjection[0], projection_y1=self.displayProjection[1])
            maxDelta = self.displayProjectionHeight_Max - self.displayTargetHeight_Max
            if (0 < maxDelta): self.display_camGroup.updateViewport(viewport_y = (self.yPos+self.internalGOffset)*self.scaler+maxDelta, viewport_height = self.displayTargetHeight_Max)
            else:              self.display_camGroup.updateViewport(viewport_y = (self.yPos+self.internalGOffset)*self.scaler, viewport_height = self.displayProjectionHeight_Max)

        #Set visibilities of items
        nDisplayTargetsLen = len(self.displayTargets)
        visibleDisplayTargetIndex_0 = nDisplayTargetsLen-int(self.displayProjection[1]/(self.elementHeight*self.scaler))-1
        visibleDisplayTargetIndex_1 = nDisplayTargetsLen-int(self.displayProjection[0]/(self.elementHeight*self.scaler))-1
        if (visibleDisplayTargetIndex_0 < 0):                   visibleDisplayTargetIndex_0 = 0
        if (nDisplayTargetsLen <= visibleDisplayTargetIndex_1): visibleDisplayTargetIndex_1 = nDisplayTargetsLen-1

        #---Find indexes to show and hide
        if (self.displayTargets_visibleIndexRange == None):
            toShow = list(range(visibleDisplayTargetIndex_0, visibleDisplayTargetIndex_1+1))
            toHide = []
        else:
            toShow = [newVisibleIndex        for newVisibleIndex        in range(visibleDisplayTargetIndex_0, visibleDisplayTargetIndex_1+1)                           if not((self.displayTargets_visibleIndexRange[0] <= newVisibleIndex) and (newVisibleIndex <= self.displayTargets_visibleIndexRange[1]))]
            toHide = [previouslyVisibleIndex for previouslyVisibleIndex in range(self.displayTargets_visibleIndexRange[0], self.displayTargets_visibleIndexRange[1]+1) if not((visibleDisplayTargetIndex_0 <= previouslyVisibleIndex)       and (previouslyVisibleIndex <= visibleDisplayTargetIndex_1))]

        #---Show items that are newly visible
        for itemIndex in toShow:
            itemKey = self.displayTargetsList[itemIndex]
            if (self.selectionList[itemKey]['textElement'].isHidden() == True): self.selectionList[itemKey]['textElement'].show()
            if (itemKey in self.selectedKeys) and (self.selectionList[itemKey]['highlightShape'].visible == False): self.selectionList[itemKey]['highlightShape'].visible = True

        #---Hide items that are no longer visible
        for itemIndex in toHide:
            itemKey = self.displayTargetsList[itemIndex]
            if (self.selectionList[itemKey]['textElement'].isHidden() == False): self.selectionList[itemKey]['textElement'].hide()
            if (self.selectionList[itemKey]['highlightShape'].visible == True): self.selectionList[itemKey]['highlightShape'].visible = False

        #Update the tracker
        self.displayTargets_visibleIndexRange = (visibleDisplayTargetIndex_0, visibleDisplayTargetIndex_1)

    def __onViewRangeUpdate_ScrollBar(self, objectInstance): 
        self.scrollBarUpdated = True

    def setName(self, name): 
        self.name = name
    
    def getName(self): 
        return self.name
    
    def isTouched(self, mouseX, mouseY): 
        return ((self.hidden == False) and (self.objectHitBox.isTouched(mouseX, mouseY) == True))
    
    def isHidden(self): 
        return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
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
        self.frameSprite.image = self.images[self.status][0]
        for selectionItemKey in self.selectionList:
            for textStyleCode in self.effectiveTextStyle: self.selectionList[selectionItemKey]['textElement'].addTextStyle(textStyleCode, self.effectiveTextStyle[textStyleCode])
            self.selectionList[selectionItemKey]['textElement'].on_GUIThemeUpdate(newDefaultTextStyle = self.effectiveTextStyle['DEFAULT'])
            if (selectionItemKey in self.selectedKeys):
                if (selectionItemKey == self.previousHoveredItemKey): self.selectionList[selectionItemKey]['highlightShape'].color = self.highlightColor_HOVEREDSEL
                else:                                                 self.selectionList[selectionItemKey]['highlightShape'].color = self.highlightColor_SELECTED
            else:
                if (selectionItemKey == self.previousHoveredItemKey): self.selectionList[selectionItemKey]['highlightShape'].color = self.highlightColor_HOVERED

        #ScrollBar GUI Theme Update
        self.scrollBar.on_GUIThemeUpdate()

    def on_LanguageUpdate(self, **kwargs):
        #Get the updated image and textStyle from the managers
        self.effectiveTextStyle = self.visualManager.getTextStyle('selectionBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize

        #Apply updated language font and text
        if (self.showIndex == True):
            nSelectionList = len(self.selectionList)
            indexStr_maxLen = len("[{:d} / {:d}] ".format(nSelectionList, nSelectionList))
            for index, selectionItemKey in enumerate(self.selectionList):
                indexStr = "[{:d} / {:d}]".format(index+1, nSelectionList)
                indexStr += " "*(indexStr_maxLen-len(indexStr))
                newEffectiveText = indexStr + self.visualManager.extractText(self.selectionList[selectionItemKey]['text'])
                self.selectionList[selectionItemKey]['textElement'].on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'], newLanguageText = newEffectiveText)
        else:
            for selectionItemKey in self.selectionList:
                newEffectiveText = self.visualManager.extractText(self.selectionList[selectionItemKey]['text'])
                self.selectionList[selectionItemKey]['textElement'].on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'], newLanguageText = newEffectiveText)
        
    def getGroupRequirement(): return 4
#GUIO - 'selectionBox_typeA' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
