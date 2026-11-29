from gui.go_base import hit_boxes, text_control

import pyglet

#GUIO - 'switch_typeC' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class switch_typeC:
    def __init__(self, **kwargs):
        #Default Graphics Parameters
        self.scaler = kwargs['scaler']; self.batch = kwargs['batch']
        
        groupOrder = kwargs.get('groupOrder', None)
        if (groupOrder == None):
            self.group_0 = kwargs['group_0']
            self.group_1 = kwargs['group_1']
            self.group_2 = kwargs['group_2']
            self.groupOrder = self.group_0.order
        else:
            self.groupOrder = groupOrder
            self.group_0 = pyglet.graphics.Group(order = self.groupOrder)
            self.group_1 = pyglet.graphics.Group(order = self.groupOrder+1)
            self.group_2 = pyglet.graphics.Group(order = self.groupOrder+2)

        self.imageManager  = kwargs['imageManager']
        self.audioManager  = kwargs['audioManager']
        self.visualManager = kwargs['visualManager']
        
        self.name = kwargs.get('name', None)
        self.xPos = kwargs.get('xPos', 0); self.yPos = kwargs.get('yPos', 0)
        self.width = kwargs.get('width', 0); self.height = kwargs.get('height', 0)
        self.style = kwargs.get('style', 'styleA')
        self.hitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)
        
        self.text = kwargs.get('text', None)
        self.fontSize = int(kwargs.get('fontSize', 100)*self.scaler)
        self.textStyle = kwargs.get('textStyle', 'default')
        self.effectiveTextStyle = self.visualManager.getTextStyle('switch_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        self.textAnchor = kwargs.get('anchor', 'CENTER')

        #Functional Object Parameters
        self.hoverFunction        = kwargs.get('hoverFunction',        None)
        self.hoverEscapeFunction  = kwargs.get('hoverEscapeFunction',  None)
        self.pressFunction        = kwargs.get('pressFunction',        None)
        self.releaseFunction      = kwargs.get('releaseFunction',      None)
        self.statusUpdateFunction = kwargs.get('statusUpdateFunction', None)
        
        self.switchStatus = kwargs.get('switchStatus', False)
        self.outlineWidth = kwargs.get('outlineWidth', 2)
        self.images = {'DEFAULT_OFF':  self.imageManager.getImageByCode("switch_typeC_"+self.style+"_DEFAULT@OFF",  self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth)),
                       'HOVERED_OFF':  self.imageManager.getImageByCode("switch_typeC_"+self.style+"_HOVERED@OFF",  self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth)),
                       'PRESSED_OFF':  self.imageManager.getImageByCode("switch_typeC_"+self.style+"_PRESSED@OFF",  self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth)),
                       'DEFAULT_ON':   self.imageManager.getImageByCode("switch_typeC_"+self.style+"_DEFAULT@ON",   self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth)),
                       'HOVERED_ON':   self.imageManager.getImageByCode("switch_typeC_"+self.style+"_HOVERED@ON",   self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth)),
                       'PRESSED_ON':   self.imageManager.getImageByCode("switch_typeC_"+self.style+"_PRESSED@ON",   self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth)),
                       'INACTIVEMASK': self.imageManager.getImageByCode("switch_typeC_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth))}
        
        if (self.switchStatus == True): self.buttonSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT_ON'][0],  batch = self.batch, group = self.group_0)
        else:                           self.buttonSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT_OFF'][0], batch = self.batch, group = self.group_0)
        self.textElement = text_control.textObject_SL(scaler = self.scaler, batch = self.batch, group = self.group_1,
                                                                  text = self.visualManager.extractText(self.text), defaultTextStyle = self.effectiveTextStyle['DEFAULT'],
                                                                  xPos = self.xPos, yPos = self.yPos, width = self.width, height = self.height, showElementBox = False, anchor = 'CENTER')
        self.textElement.addTextStyle('HOVERED',  self.effectiveTextStyle['HOVERED'])
        self.textElement.addTextStyle('PRESSED',  self.effectiveTextStyle['PRESSED'])
        self.textElement.addTextStyle('INACTIVE', self.effectiveTextStyle['INACTIVE'])
        self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_2); self.inactiveMask.visible = False


        self.status = 'DEFAULT'
        self.hidden = False; self.deactivated = False

        self.setStatus(self.switchStatus, callStatusUpdateFunction = False)

    def process(self, t_elapsed_ns): pass

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        if eType == "HOVERENTERED":
            self.status = "HOVERED"
            if active:
                self.audioManager.playAudioByCode('switch_typeA_HOVERED_A')
                if self.switchStatus: self.buttonSprite.image = self.images['HOVERED_ON'][0]
                else:                 self.buttonSprite.image = self.images['HOVERED_OFF'][0]
                if self.hoverFunction: self.hoverFunction(self)

        elif eType == "HOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                if self.switchStatus: self.buttonSprite.image = self.images['DEFAULT_ON'][0]
                else:                 self.buttonSprite.image = self.images['DEFAULT_OFF'][0]

        elif eType == "DHOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                if self.switchStatus: self.buttonSprite.image = self.images['DEFAULT_ON'][0]
                else:                 self.buttonSprite.image = self.images['DEFAULT_OFF'][0]

        elif eType == "PRESSED":
            self.status = "PRESSED"
            if active:
                self.audioManager.playAudioByCode('switch_typeA_PRESSED_A')
                if self.switchStatus: self.buttonSprite.image = self.images['PRESSED_ON'][0]
                else:                 self.buttonSprite.image = self.images['PRESSED_OFF'][0]
                if self.pressFunction: self.pressFunction(self)

        elif eType == "RELEASED":
            if self.status == "PRESSED":
                self.status = "HOVERED"
                if active:
                    self.switchStatus = not self.switchStatus
                    self.audioManager.playAudioByCode('switch_typeA_RELEASED_A')
                    if self.switchStatus: self.buttonSprite.image = self.images['HOVERED_ON'][0]
                    else:                 self.buttonSprite.image = self.images['HOVERED_OFF'][0]
                    if self.releaseFunction:      self.releaseFunction(self)
                    if self.statusUpdateFunction: self.statusUpdateFunction(self)

    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.buttonSprite.visible = True
        if (self.deactivated == True): self.inactiveMask.visible = True
        self.textElement.show()

    def hide(self):
        self.hidden = True
        self.buttonSprite.visible = False
        self.inactiveMask.visible = False
        self.textElement.hide()

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y;
        self.buttonSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.buttonSprite.z)
        self.textElement.moveTo(x = self.xPos, y = self.yPos)
        self.inactiveMask.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.inactiveMask.z)
        self.hitBox.reposition(xPos = self.xPos, yPos = self.yPos)

    def resize(self, width, height):
        self.width = width; self.height = height
        self.textElement.changeSize(width = self.width, height = self.height)
        self.images['DEFAULT_OFF']  = self.imageManager.getImageByCode("switch_typeC_"+self.style+"_DEFAULT@OFF",  self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth))
        self.images['HOVERED_OFF']  = self.imageManager.getImageByCode("switch_typeC_"+self.style+"_HOVERED@OFF",  self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth))
        self.images['PRESSED_OFF']  = self.imageManager.getImageByCode("switch_typeC_"+self.style+"_PRESSED@OFF",  self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth))
        self.images['DEFAULT_ON']   = self.imageManager.getImageByCode("switch_typeC_"+self.style+"_DEFAULT@ON",   self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth))
        self.images['HOVERED_ON']   = self.imageManager.getImageByCode("switch_typeC_"+self.style+"_HOVERED@ON",   self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth))
        self.images['PRESSED_ON']   = self.imageManager.getImageByCode("switch_typeC_"+self.style+"_PRESSED@ON",   self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth))
        self.images['INACTIVEMASK'] = self.imageManager.getImageByCode("switch_typeC_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler, objectSpecificCode = "{:d}".format(self.outlineWidth))
        if (self.switchStatus == True): self.buttonSprite.image = self.images[self.status+'_ON'][0]
        else:                           self.buttonSprite.image = self.images[self.status+'_OFF'][0]
        self.inactiveMask.image = self.images['INACTIVEMASK'][0]
        self.hitBox.resize(width = self.width, height = self.height)

    def activate(self):
        if not self.hidden:
            self.inactiveMask.visible = False
            self.textElement.editTextStyle('all', self.status)
            if self.switchStatus: self.buttonSprite.image = self.images[f'{self.status}_ON'][0]
            else:                 self.buttonSprite.image = self.images[f'{self.status}_OFF'][0]
        self.deactivated = False

    def deactivate(self):
        if (self.hidden == False): 
            self.inactiveMask.visible = True
            self.textElement.editTextStyle('all', 'INACTIVE')
        self.deactivated = True
        
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return self.hitBox.isTouched(mouseX, mouseY)
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        self.images['DEFAULT_ON']  = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_ON'][1])
        self.images['HOVERED_ON']  = self.imageManager.getImageByLoadIndex(self.images['HOVERED_ON'][1])
        self.images['PRESSED_ON']  = self.imageManager.getImageByLoadIndex(self.images['PRESSED_ON'][1])
        self.images['DEFAULT_OFF'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT_OFF'][1])
        self.images['HOVERED_OFF'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED_OFF'][1])
        self.images['PRESSED_OFF'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED_OFF'][1])
        self.effectiveTextStyle = self.visualManager.getTextStyle('switch_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize

        if (self.switchStatus == True): self.buttonSprite.image = self.images[self.status+'_ON'][0]
        else:                           self.buttonSprite.image = self.images[self.status+'_OFF'][0]
        self.textElement.addTextStyle('HOVERED',  self.effectiveTextStyle['HOVERED'])
        self.textElement.addTextStyle('PRESSED',  self.effectiveTextStyle['PRESSED'])
        self.textElement.addTextStyle('INACTIVE', self.effectiveTextStyle['INACTIVE'])
        self.textElement.on_GUIThemeUpdate(newDefaultTextStyle = self.effectiveTextStyle['DEFAULT'])

    def on_LanguageUpdate(self, **kwargs):
        self.effectiveTextStyle = self.visualManager.getTextStyle('switch_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        previousText = self.textElement.getText(); newText = self.visualManager.extractText(self.text)
        if (previousText == newText): self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'])
        else:                         self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'], newLanguageText = newText)

    def getStatus(self): return self.switchStatus

    def setStatus(self, status, callStatusUpdateFunction = True):
        if (status != self.switchStatus):
            self.switchStatus = status
            if (self.switchStatus == True): self.buttonSprite.image = self.images[self.status+'_ON'][0]
            else:                           self.buttonSprite.image = self.images[self.status+'_OFF'][0]
            if ((callStatusUpdateFunction == True) and (self.statusUpdateFunction != None)): self.statusUpdateFunction(self)
        
    def getGroupRequirement(): return 2
#GUIO - 'switch_typeC' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
