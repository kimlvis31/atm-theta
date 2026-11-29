from gui.go_base import hit_boxes, text_control
from .selectionBox_typeA import selectionBox_typeA

import termcolor
import pyglet

#GUIO - 'selectionBox_typeB' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class selectionBox_typeB:
    def __init__(self, **kwargs):
        #Default Graphics Parameters
        self.scaler = kwargs['scaler']; self.batch = kwargs['batch']
        
        groupOrder = kwargs.get('groupOrder', None)
        if (groupOrder == None):
            self.group_0 = kwargs['group_0']
            self.group_1 = kwargs['group_1'] 
            self.group_2 = kwargs['group_2']
            self.group_10 = kwargs['group_10'] #group_2 for selectionBox_typeA
            self.group_11 = kwargs['group_11'] #group_3 for selectionBox_typeA
            self.group_12 = kwargs['group_12'] #group_3 for selectionBox_typeA
            self.group_13 = kwargs['group_13'] #group_3 for selectionBox_typeA
            self.group_14 = kwargs['group_14'] #group_3 for selectionBox_typeA
            self.groupOrder = self.group_0.order
        else:
            self.groupOrder = groupOrder
            self.group_0 = pyglet.graphics.Group(order = self.groupOrder)
            self.group_1 = pyglet.graphics.Group(order = self.groupOrder+1)
            self.group_2 = pyglet.graphics.Group(order = self.groupOrder+2)
            self.group_10 = pyglet.graphics.Group(order = self.groupOrder+10)
            self.group_11 = pyglet.graphics.Group(order = self.groupOrder+11)
            self.group_12 = pyglet.graphics.Group(order = self.groupOrder+12)
            self.group_13 = pyglet.graphics.Group(order = self.groupOrder+13)
            self.group_14 = pyglet.graphics.Group(order = self.groupOrder+14)

        self.imageManager  = kwargs['imageManager']
        self.audioManager  = kwargs['audioManager']
        self.visualManager = kwargs['visualManager']
        
        self.name = kwargs.get('name', None)
        self.xPos = kwargs.get('xPos', 0); self.yPos = kwargs.get('yPos', 0)
        self.width = kwargs.get('width', 0); self.height = kwargs.get('height', 0)
        self.style = kwargs.get('style', 'styleA')

        fontSize_unscaled = kwargs.get('fontSize', 100)
        self.fontSize = int(fontSize_unscaled*self.scaler)
        self.textStyle = kwargs.get('textStyle', 'default')
        self.effectiveTextStyle = self.visualManager.getTextStyle('selectionBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize

        self.hitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)

        #Functional Object Parameters
        self.hoverFunction       = kwargs.get('hoverFunction',       None)
        self.hoverEscapeFunction = kwargs.get('hoverEscapeFunction', None)
        self.pressFunction       = kwargs.get('pressFunction',       None)
        self.releaseFunction     = kwargs.get('releaseFunction',     None)
        self.selectionUpdateFunction = kwargs.get('selectionUpdateFunction', None)
        
        self.nDisplay_max = kwargs.get('nDisplay', 10)
        self.nDisplay_effective = 0
        self.expansionDir = kwargs.get('expansionDir', 0)
        if (groupOrder == None):
            if   (self.expansionDir == 0): sb_yPos = self.yPos-(self.nDisplay_effective*self.height+50*2)
            elif (self.expansionDir == 1): sb_yPos = self.yPos+self.height
            self.selectionBoxTypeA = selectionBox_typeA(windowInstance = kwargs['windowInstance'], scaler = self.scaler, batch = self.batch, imageManager = self.imageManager, audioManager = self.audioManager, visualManager = self.visualManager, 
                                                        group_0 = self.group_10, group_1 = self.group_11, group_2 = self.group_12, group_3 = self.group_13, group_4 = self.group_14,
                                                        xPos=self.xPos, yPos=sb_yPos, width=self.width, height=self.nDisplay_max*self.height+50*2, style=self.style, radius = int(self.height/3*self.scaler), fontSize = fontSize_unscaled,
                                                        multiSelect = False, singularSelect_allowRelease = False, showIndex = kwargs.get('showIndex', False))
        else:
            if   (self.expansionDir == 0): sb_yPos = self.yPos-(self.nDisplay_effective*self.height+50*2)
            elif (self.expansionDir == 1): sb_yPos = self.yPos+self.height
            self.selectionBoxTypeA = selectionBox_typeA(windowInstance = kwargs['windowInstance'], scaler = self.scaler, batch = self.batch, imageManager = self.imageManager, audioManager = self.audioManager, visualManager = self.visualManager, groupOrder = self.groupOrder+10,
                                                        xPos=self.xPos, yPos=sb_yPos, width=self.width, height=self.nDisplay_max*self.height+50*2, style=self.style, radius = int(self.height/3*self.scaler), fontSize = fontSize_unscaled,
                                                        multiSelect = False, singularSelect_allowRelease = False, showIndex = kwargs.get('showIndex', False))

        self.selectionBoxTypeA.process(1e9)
        self.selectionBoxTypeA.hide()
        self.selectedKey = None

        textBoxWidth = self.width-self.selectionBoxTypeA.scrollBarWidth-self.selectionBoxTypeA.internalGOffset*2
        self.images = {'DEFAULTC':     self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_DEFAULTC",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler))),
                       'HOVEREDC':     self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_HOVEREDC",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler))),
                       'PRESSEDC':     self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_PRESSEDC",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler))),
                       'DEFAULTO':     self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_DEFAULTO",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler))),
                       'HOVEREDO':     self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_HOVEREDO",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler))),
                       'PRESSEDO':     self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_PRESSEDO",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler))),
                       'INACTIVEMASK': self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler)))}
        
        self.mainBoxSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULTC'][0], batch = self.batch, group = self.group_0)
        self.textElement = text_control.textObject_SL(scaler = self.scaler, batch = self.batch, group = self.group_1,
                                                                  text = "", defaultTextStyle = self.effectiveTextStyle['DEFAULT'], auxillaryTextStyles = self.effectiveTextStyle,
                                                                  xPos = self.xPos, yPos = self.yPos, width = textBoxWidth, height = self.height, showElementBox = False, anchor = 'CENTER')
        self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_2); self.inactiveMask.visible = False
        

        self.status = "DEFAULT"; self.statusDir = 'C'; self.lastFocusedBox = None
        self.hidden = False; self.deactivated = False

    def process(self, t_elapsed_ns):
        self.selectionBoxTypeA.process(t_elapsed_ns)

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        if active:
            if   self.hitBox.isTouched(event['x'], event['y']):            focusedBox = 'MAINBOX'
            elif self.selectionBoxTypeA.isTouched(event['x'], event['y']): focusedBox = 'SELECTIONBOX'
            else:                                                           focusedBox = None
        else:
            focusedBox = None

        if eType == "HOVERENTERED":
            if active:
                if focusedBox == 'MAINBOX':
                    if self.status == 'DEFAULT':
                        self.audioManager.playAudioByCode('button_typeA_HOVERED_A')
                        self.status = "HOVERED"
                        self.mainBoxSprite.image = self.images["HOVERED"+self.statusDir][0]
                elif focusedBox == 'SELECTIONBOX': self.selectionBoxTypeA.handleMouseEvent(event)
                if self.hoverFunction: self.hoverFunction(self)
            self.lastFocusedBox = focusedBox

        elif eType == "HOVERESCAPED":
            if active:
                if self.lastFocusedBox == 'MAINBOX':
                    if self.status == 'HOVERED':
                        self.status = "DEFAULT"
                        self.mainBoxSprite.image = self.images["DEFAULT"+self.statusDir][0]
                        if self.hoverEscapeFunction: self.hoverEscapeFunction(self)
                elif self.lastFocusedBox == 'SELECTIONBOX': self.selectionBoxTypeA.handleMouseEvent(event)

        elif eType == "DHOVERESCAPED":
            if active:
                if self.lastFocusedBox == 'MAINBOX':
                    if self.selectionBoxTypeA.isHidden() == False:
                        self.status = "DEFAULT"
                        self.mainBoxSprite.image = self.images["DEFAULT"+self.statusDir][0]
                elif self.lastFocusedBox == 'SELECTIONBOX': self.selectionBoxTypeA.handleMouseEvent(event)

        elif eType == "PRESSED":
            if active:
                if focusedBox == 'MAINBOX':
                    self.audioManager.playAudioByCode('button_typeA_PRESSED_A')
                    self.status = "PRESSED"
                    self.mainBoxSprite.image = self.images["PRESSED"+self.statusDir][0]
                    if self.pressFunction: self.pressFunction(self)
                elif focusedBox == 'SELECTIONBOX': self.selectionBoxTypeA.handleMouseEvent(event)

        elif eType == "RELEASED":
            if active:
                if focusedBox == 'MAINBOX':
                    if self.status == "PRESSED":
                        self.audioManager.playAudioByCode('button_typeA_RELEASED_A')
                        if self.statusDir == 'C':
                            self.status = "PRESSED"; self.statusDir = 'O'
                            if 0 < self.nDisplay_effective: self.selectionBoxTypeA.show()
                            self.mainBoxSprite.image = self.images['PRESSEDO'][0]
                        elif self.statusDir == 'O':
                            self.status = "HOVERED"; self.statusDir = 'C'
                            if 0 < self.nDisplay_effective: self.selectionBoxTypeA.hide()
                            self.mainBoxSprite.image = self.images['HOVEREDC'][0]
                        if self.releaseFunction: self.releaseFunction(self)
                elif focusedBox == 'SELECTIONBOX':
                    self.selectionBoxTypeA.handleMouseEvent(event)
                    newSelectedKeys = self.selectionBoxTypeA.getSelected()
                    nNewSelectedKeys = len(newSelectedKeys)
                    if (nNewSelectedKeys == 1) and (newSelectedKeys[0] != self.selectedKey):
                        self.selectedKey = newSelectedKeys[0]
                        selectedItemInfo = self.selectionBoxTypeA.getSelectionListItemInfo(self.selectedKey)
                        selectedItemText = self.visualManager.extractText(selectedItemInfo['text'])
                        self.textElement.setText(selectedItemText)
                        if selectedItemInfo['textStyles'] == None: self.textElement.editTextStyle((0, len(selectedItemText)), 'DEFAULT')
                        else:
                            for textStyle in selectedItemInfo['textStyles']: self.textElement.editTextStyle(textStyle[0], textStyle[1])
                        if self.selectionUpdateFunction: self.selectionUpdateFunction(self)
                        self.selectionBoxTypeA.hide()
                        self.status = "DEFAULT"; self.statusDir = 'C'
                        self.mainBoxSprite.image = self.images['DEFAULTC'][0]
                    elif 1 < nNewSelectedKeys: print(termcolor.colored("Abnormal Case Detected For 'selectionBox_typeB': nNewSelectedKeys == {:d}".format(nNewSelectedKeys), 'light_red'))
                elif focusedBox == None:
                    if self.statusDir == 'O': self.selectionBoxTypeA.hide()
                    self.status = "DEFAULT"; self.statusDir = 'C'
                    self.mainBoxSprite.image = self.images['DEFAULTC'][0]

        elif eType == "MOVED":
            if active:
                if   focusedBox == 'MAINBOX' and self.lastFocusedBox == 'SELECTIONBOX': self.selectionBoxTypeA.handleMouseEvent({'eType': 'HOVERESCAPED', 'x': event['x'], 'y': event['y']})
                elif focusedBox == 'SELECTIONBOX':
                    if self.lastFocusedBox == 'MAINBOX': self.selectionBoxTypeA.handleMouseEvent({'eType': 'HOVERENTERED', 'x': event['x'], 'y': event['y']})
                    else:                                self.selectionBoxTypeA.handleMouseEvent(event)

        elif eType == "DRAGGED":
            if active: self.selectionBoxTypeA.handleMouseEvent(event)

        elif eType == "SCROLLED":
            if active:
                if focusedBox == 'SELECTIONBOX': self.selectionBoxTypeA.handleMouseEvent(event)

        elif eType == "SELECTIONESCAPED":
            if active:
                self.selectionBoxTypeA.hide()
                self.status = "DEFAULT"; self.statusDir = 'C'
                self.mainBoxSprite.image = self.images["DEFAULT"+self.statusDir][0]

        self.lastFocusedBox = focusedBox

    def handleKeyEvent(self, event): 
        pass

    def show(self):
        self.hidden = False
        self.mainBoxSprite.visible = True
        if self.deactivated: 
            self.inactiveMask.visible = True
        self.textElement.show()
        if self.statusDir == 'O':
            self.selectionBoxTypeA.show()

    def hide(self):
        self.hidden = True
        self.mainBoxSprite.visible = False
        self.inactiveMask.visible = False
        self.textElement.hide()
        self.selectionBoxTypeA.hide()

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y
        if   (self.expansionDir == 0): self.selectionBoxTypeA.moveTo(x = self.xPos, y = self.yPos-(self.nDisplay_effective*self.height+50*2))
        elif (self.expansionDir == 1): self.selectionBoxTypeA.moveTo(x = self.xPos, y = self.yPos+self.height)
        self.mainBoxSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.mainBoxSprite.z)
        self.inactiveMask.position  = (self.xPos*self.scaler, self.yPos*self.scaler, self.inactiveMask.z)
        self.textElement.moveTo(x = self.xPos, y = self.yPos)
        self.hitBox.reposition(xPos = self.xPos, yPos = self.yPos)

    def resize(self, width, height):
        self.width = width; self.height = height

        textBoxWidth = self.width-self.selectionBoxTypeA.scrollBarWidth-self.selectionBoxTypeA.internalGOffset*2
        self.images['DEFAULTC']     = self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_DEFAULTC",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler)))
        self.images['HOVEREDC']     = self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_HOVEREDC",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler)))
        self.images['PRESSEDC']     = self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_PRESSEDC",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler)))
        self.images['DEFAULTO']     = self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_DEFAULTO",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler)))
        self.images['HOVEREDO']     = self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_HOVEREDO",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler)))
        self.images['PRESSEDO']     = self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_PRESSEDO",     self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler)))
        self.images['INACTIVEMASK'] = self.imageManager.getImageByCode("selectionBox_typeB_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}_{:d}".format(round(self.height/2*self.scaler), round(textBoxWidth*self.scaler)))
        self.mainBoxSprite.image = self.images[self.status+self.statusDir][0]
        self.inactiveMask.image  = self.images['INACTIVEMASK'][0]
        self.textElement.changeSize(width = textBoxWidth, height = self.height)
        self.hitBox.resize(width = self.width, height = self.height)

        if (0 < self.nDisplay_effective):
            self.selectionBoxTypeA.resize(width = self.width, height = self.nDisplay_effective*self.height+50*2)
            if   (self.expansionDir == 0): self.selectionBoxTypeA.moveTo(x = self.xPos, y = self.yPos-(self.nDisplay_effective*self.height+50*2))
            elif (self.expansionDir == 1): self.selectionBoxTypeA.moveTo(x = self.xPos, y = self.yPos+self.height)

    def activate(self):
        if not self.hidden: self.inactiveMask.visible = False
        self.deactivated = False
        self.mainBoxSprite.image = self.images[self.status+self.statusDir][0]

    def deactivate(self):
        if (self.hidden == False): self.inactiveMask.visible = True
        self.deactivated = True

    def addTextStyle(self, textStyleCode, textStyle):
        self.effectiveTextStyle[textStyleCode] = textStyle.copy()
        self.effectiveTextStyle[textStyleCode]['font_size'] = self.fontSize
        self.textElement.addTextStyle(textStyleCode, self.effectiveTextStyle[textStyleCode])
        self.selectionBoxTypeA.addTextStyle(textStyleCode, textStyle)

    def setSelectionList(self, selectionList, displayTargets = None, keepSelected = False, callSelectionUpdateFunction = False):
        self.selectionBoxTypeA.setSelectionList(selectionList, displayTargets, keepSelected, callSelectionUpdateFunction)
        if   (displayTargets == 'all'): nDisplayTargets = len(selectionList)
        elif (displayTargets == None):  nDisplayTargets = 0
        else:                           nDisplayTargets = len(displayTargets)
        self.nDisplay_effective = min([nDisplayTargets, self.nDisplay_max])
        if (0 < self.nDisplay_effective):
            self.selectionBoxTypeA.resize(width = self.width, height = self.nDisplay_effective*self.height+50*2)
            if   (self.expansionDir == 0): self.selectionBoxTypeA.moveTo(x = self.xPos, y = self.yPos-(self.nDisplay_effective*self.height+50*2))
            elif (self.expansionDir == 1): self.selectionBoxTypeA.moveTo(x = self.xPos, y = self.yPos+self.height)
        if (len(self.selectionBoxTypeA.selectedKeysList) == 0):
            self.selectedKey = None
            self.textElement.deleteText('all')

    def clearSelectionList(self):
        self.selectionBoxTypeA.clearSelectionList()

    def editSelectionListItem(self, itemKey, item):
        self.selectionBoxTypeA.editSelectionListItem(itemKey, item)
        
    def setDisplayTargets(self, displayTargets):
        self.selectionBoxTypeA.setDisplayTargets(displayTargets)
        if   (displayTargets == 'all'): nDisplayTargets = len(self.selectionBoxTypeA.getSelectionList())
        elif (displayTargets == None):  nDisplayTargets = 0
        else:                           nDisplayTargets = len(displayTargets)
        self.nDisplay_effective = min([nDisplayTargets, self.nDisplay_max])
        if (0 < self.nDisplay_effective):
            self.selectionBoxTypeA.resize(width = self.width, height = self.nDisplay_effective*self.height+50*2)
            if   (self.expansionDir == 0): self.selectionBoxTypeA.moveTo(x = self.xPos, y = self.yPos-(self.nDisplay_effective*self.height+50*2))
            elif (self.expansionDir == 1): self.selectionBoxTypeA.moveTo(x = self.xPos, y = self.yPos+self.height)

    def setSelected(self, itemKey, callSelectionUpdateFunction = True):
        if (itemKey == None): self.selectionBoxTypeA.clearSelected()
        else:                 self.selectionBoxTypeA.addSelected(itemKey = itemKey, additionType = 1, callSelectionUpdateFunction = False)
        try:    newSelectedKey = self.selectionBoxTypeA.getSelected()[0]
        except: newSelectedKey = None
        if (self.selectedKey != newSelectedKey):
            self.selectedKey = newSelectedKey
            if (self.selectedKey == None): self.textElement.deleteText('all')
            else:                          self.textElement.setText(self.visualManager.extractText(self.selectionBoxTypeA.getSelectionListItemInfo(self.selectedKey)['text']))
            if ((callSelectionUpdateFunction == True) and (self.selectionUpdateFunction != None)): self.selectionUpdateFunction(self)
        
    def getSelected(self):
        return self.selectedKey

    def setName(self, name): 
        self.name = name
    
    def getName(self): 
        return self.name
    
    def isTouched(self, mouseX, mouseY):
        return ((self.hidden == False) and (self.hitBox.isTouched(mouseX, mouseY) or self.selectionBoxTypeA.isTouched(mouseX, mouseY)))
    
    def isHidden(self): 
        return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        #Get the updated image and textStyle from the managers
        self.images['DEFAULTC'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULTC'][1])
        self.images['HOVEREDC'] = self.imageManager.getImageByLoadIndex(self.images['HOVEREDC'][1])
        self.images['PRESSEDC'] = self.imageManager.getImageByLoadIndex(self.images['PRESSEDC'][1])
        self.images['DEFAULTO'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULTO'][1])
        self.images['HOVEREDO'] = self.imageManager.getImageByLoadIndex(self.images['HOVEREDO'][1])
        self.images['PRESSEDO'] = self.imageManager.getImageByLoadIndex(self.images['PRESSEDO'][1])
        self.effectiveTextStyle = self.visualManager.getTextStyle('selectionBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        #Apply the updated image and textStyle
        self.mainBoxSprite.image = self.images[self.status+self.statusDir][0]
        self.textElement.on_GUIThemeUpdate(newDefaultTextStyle = self.effectiveTextStyle['DEFAULT'])
        self.selectionBoxTypeA.on_GUIThemeUpdate()

    def on_LanguageUpdate(self, **kwargs):
        #Get the updated image and textStyle from the managers
        self.effectiveTextStyle = self.visualManager.getTextStyle('selectionBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        
        #Apply updated language font and text
        if (self.selectedKey != None):
            newText = self.visualManager.extractText(self.selectionBoxTypeA.getSelectionListItemInfo(self.selectedKey)['text'])
            self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'], newLanguageText = newText)

        self.selectionBoxTypeA.on_LanguageUpdate(**kwargs)
        if (self.statusDir == "C"): self.selectionBoxTypeA.hide()
        
    def getGroupRequirement(): 
        return 14
#GUIO - 'selectionBox_typeB' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
