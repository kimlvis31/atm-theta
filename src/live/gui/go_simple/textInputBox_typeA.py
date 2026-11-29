from gui.go_base import hit_boxes, text_control

import pyglet

#GUIO - 'textInputBox_typeA' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class textInputBox_typeA:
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
        self.align = kwargs.get('horizontal', 0);
        self.style = kwargs.get('style', None)
        self.text = kwargs.get('text', "")
        self.fontSize = int(kwargs.get('fontSize', 100)*self.scaler)
        self.textStyle = kwargs.get('textStyle', 'default')
        self.effectiveTextStyle = self.visualManager.getTextStyle('textInputBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize

        self.hitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)

        #Functional Object Parameters
        self.hoverFunction       = kwargs.get('hoverFunction',       None)
        self.hoverEscapeFunction = kwargs.get('hoverEscapeFunction', None)
        self.pressFunction       = kwargs.get('pressFunction',       None)
        self.releaseFunction     = kwargs.get('releaseFunction',     None)
        self.textUpdateFunction = kwargs.get('textUpdateFunction', None)

        if (self.style == None):
            self.images = {'INACTIVEMASK': self.imageManager.getImageByCode("textInputBox_typeA_RAW_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)}
            self.textElement = text_control.textObject_SL_IE(scaler = self.scaler, batch = self.batch, group = self.group_1, 
                                                                         text = self.visualManager.extractText(self.text), defaultTextStyle = self.effectiveTextStyle['DEFAULT'],
                                                                         xPos = self.xPos, yPos = self.yPos, width = self.width, height = self.height, showElementBox = False, anchor = 'W',
                                                                         textUpdateFunction = self.__onTextUpdate)
            self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_2); self.inactiveMask.visible = False
        else:
            self.images = {'DEFAULT': self.imageManager.getImageByCode("textInputBox_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler),
                           'HOVERED': self.imageManager.getImageByCode("textInputBox_typeA_"+self.style+"_HOVERED", self.width*self.scaler, self.height*self.scaler),
                           'PRESSED': self.imageManager.getImageByCode("textInputBox_typeA_"+self.style+"_PRESSED", self.width*self.scaler, self.height*self.scaler),
                           'INACTIVEMASK': self.imageManager.getImageByCode("textInputBox_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)}
            self.frameSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0], batch = self.batch, group = self.group_0)
            if (self.style == 'styleA'): self.gOffsetX = self.height/4; self.gOffsetY = self.height/10
            self.textElement = text_control.textObject_SL_IE(scaler = self.scaler, batch = self.batch, group = self.group_1, 
                                                                         text = self.visualManager.extractText(self.text), defaultTextStyle = self.effectiveTextStyle['DEFAULT'],
                                                                         xPos = self.xPos+self.gOffsetX, yPos = self.yPos+self.gOffsetY, width = self.width-self.gOffsetX*2, height = self.height-self.gOffsetY*2, showElementBox = False, anchor = 'W',
                                                                         textUpdateFunction = self.__onTextUpdate)
            self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_2); self.inactiveMask.visible = False

        #Object Graphics Control Variables
        self.status = "DEFAULT"; self.focused = False
        self.deactivated = False; self.hidden = False

    def process(self, t_elapsed_ns):
        processResult = self.textElement.process(t_elapsed_ns)
        if   (processResult == 'textUpdated'):      self.audioManager.playAudioByCode('textInputBox_typeA_TEXTEDITED_A')
        elif (processResult == 'selectionUpdated'): self.audioManager.playAudioByCode('textInputBox_typeA_POSMOVED_A')

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        handlerResult = self.textElement.handleMouseEvent(event) if active else None

        if eType == "HOVERENTERED":
            if not self.focused:
                self.status = "HOVERED"
                if active:
                    self.audioManager.playAudioByCode('textInputBox_typeA_HOVERED_A')
                    if self.style: self.frameSprite.image = self.images[self.status][0]
                    if self.hoverFunction: self.hoverFunction(self)

        elif eType == "HOVERESCAPED":
            if not self.focused:
                self.status = "DEFAULT"
                if active:
                    if self.style: self.frameSprite.image = self.images[self.status][0]

        elif eType == "PRESSED":
            self.status = "PRESSED"
            if active:
                self.audioManager.playAudioByCode('textInputBox_typeA_PRESSED_A')
                if self.style: self.frameSprite.image = self.images[self.status][0]
                if self.pressFunction: self.pressFunction(self)

        elif eType == "RELEASED":
            if self.status == "PRESSED":
                self.focused = True
                if active:
                    self.audioManager.playAudioByCode('textInputBox_typeA_RELEASED_A')
                    if self.releaseFunction: self.releaseFunction(self)

        elif eType == "DRAGGED":
            if active:
                if handlerResult == 'selectionUpdated':
                    self.audioManager.playAudioByCode('textInputBox_typeA_POSMOVED_A')

        elif eType == "SELECTIONESCAPED":
            self.status = "DEFAULT"
            self.focused = False
            if active:
                if self.style: self.frameSprite.image = self.images[self.status][0]

    def handleKeyEvent(self, event):
        if not((self.deactivated == True) or (self.hidden == True)):
            if (event['eType'] == "SELECTIONESCAPED"):
                self.status = "DEFAULT"
                if (self.style != None): self.frameSprite.image = self.images[self.status][0]
                self.focused = False
            handlerResult = self.textElement.handleKeyEvent(event)
            if   (handlerResult == 'textUpdated'):      self.audioManager.playAudioByCode('textInputBox_typeA_TEXTEDITED_A')
            elif (handlerResult == 'selectionUpdated'): self.audioManager.playAudioByCode('textInputBox_typeA_POSMOVED_A')

    def show(self):
        self.hidden = False
        self.frameSprite.visible = True
        self.textElement.show()
        if (self.deactivated == True): self.inactiveMask.visible = True

    def hide(self):
        self.hidden = True
        self.frameSprite.visible = False
        self.textElement.hide()
        self.inactiveMask.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y
        if (self.style == None): self.textElement.moveTo(x = self.xPos, y = self.yPos)
        else: 
            self.frameSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.frameSprite.z)
            self.textElement.moveTo(x = self.xPos+self.gOffsetX, y = self.yPos+self.gOffsetY)
        self.inactiveMask.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.inactiveMask.z)
        self.hitBox.reposition(xPos = self.xPos, yPos = self.yPos)

    def resize(self, width, height):
        self.width = width; self.height = height
        if (self.style == None): self.textElement.changeSize(width = self.width, height = self.height)
        else:
            self.images['DEFAULT'] = self.imageManager.getImageByCode("textInputBox_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)
            self.images['HOVERED'] = self.imageManager.getImageByCode("textInputBox_typeA_"+self.style+"_HOVERED", self.width*self.scaler, self.height*self.scaler)
            self.images['PRESSED'] = self.imageManager.getImageByCode("textInputBox_typeA_"+self.style+"_PRESSED", self.width*self.scaler, self.height*self.scaler)
            self.frameSprite.image = self.images[self.status][0]
            if (self.style == 'styleA'): self.gOffsetX = self.height/4; self.gOffsetY = self.height/10
            self.textElement.changeSize(width = self.width-self.gOffsetX*2, height = self.height-self.gOffsetY*2)
            self.textElement.moveTo(x = self.xPos+self.gOffsetX, y = self.yPos+self.gOffsetY)
        self.images['INACTIVEMASK'] = self.imageManager.getImageByCode("textInputBox_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)
        self.inactiveMask.image = self.images['INACTIVEMASK'][0]
        self.hitBox.resize(width = self.width, height = self.height)

    def activate(self):
        self.deactivated = False
        self.inactiveMask.visible = False
        if self.style: self.frameSprite.image = self.images[self.status][0]

    def deactivate(self):
        self.deactivated = True
        if (self.hidden == False): self.inactiveMask.visible = True
        
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return self.hitBox.isTouched(mouseX, mouseY)
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        #Get the updated image and textStyle from the managers
        if (self.style != None):
            self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
            self.images['HOVERED'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED'][1])
            self.images['PRESSED'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED'][1])
        self.effectiveTextStyle = self.visualManager.getTextStyle('textInputBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        #Apply the updated image and textStyle
        if (self.style != None): self.frameSprite.image = self.images[self.status][0]
        self.textElement.on_GUIThemeUpdate(newDefaultTextStyle = self.effectiveTextStyle[self.status])
    def on_LanguageUpdate(self, **kwargs):
        self.effectiveTextStyle = self.visualManager.getTextStyle('textInputBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'])

    def updateText(self, text):
        self.textElement.setText(text)

    def getText(self):
        return self.textElement.getText()

    def __onTextUpdate(self, textElementInstance):
        if (self.textUpdateFunction != None): self.textUpdateFunction(self)
        
    def getGroupRequirement(): return 2
#GUIO - 'textInputBox_typeA' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
