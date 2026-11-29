from gui.go_base import hit_boxes, text_control

import pyglet

#GUIO - 'button_typeA' ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class button_typeA:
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
        self.text = kwargs.get('text', "")
        self.fontSize = int(kwargs.get('fontSize', 100)*self.scaler)
        self.textStyle = kwargs.get('textStyle', 'default')
        self.effectiveTextStyle = self.visualManager.getTextStyle('button_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        self.hitBox = hit_boxes.hitBox_Rectangular(self.xPos, self.yPos, self.width, self.height)

        #Functional Object Parameters
        self.hoverFunction       = kwargs.get('hoverFunction',       None)
        self.hoverEscapeFunction = kwargs.get('hoverEscapeFunction', None)
        self.pressFunction       = kwargs.get('pressFunction',       None)
        self.releaseFunction     = kwargs.get('releaseFunction',     None)
        
        self.images = {'DEFAULT':  self.imageManager.getImageByCode("button_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler),
                       'HOVERED':  self.imageManager.getImageByCode("button_typeA_"+self.style+"_HOVERED", self.width*self.scaler, self.height*self.scaler),
                       'PRESSED':  self.imageManager.getImageByCode("button_typeA_"+self.style+"_PRESSED", self.width*self.scaler, self.height*self.scaler),
                       'INACTIVEMASK': self.imageManager.getImageByCode("button_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)}

        self.buttonSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0], batch = self.batch, group = self.group_0)
        self.textElement = text_control.textObject_SL(scaler = self.scaler, batch = self.batch, group = self.group_1,
                                                                  text = self.visualManager.extractText(self.text), defaultTextStyle = self.effectiveTextStyle['DEFAULT'],
                                                                  xPos = self.xPos, yPos = self.yPos, width = self.width, height = self.height, showElementBox = False, anchor = 'CENTER')
        self.textElement.addTextStyle('HOVERED',  self.effectiveTextStyle['HOVERED'])
        self.textElement.addTextStyle('PRESSED',  self.effectiveTextStyle['PRESSED'])
        self.textElement.addTextStyle('INACTIVE', self.effectiveTextStyle['INACTIVE'])
        self.inactiveMask = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['INACTIVEMASK'][0], batch = self.batch, group = self.group_2); self.inactiveMask.visible = False

        self.status = "DEFAULT"
        self.hidden = False; self.deactivated = False

    def process(self, t_elapsed_ns): pass

    def handleMouseEvent(self, event):
        eType = event['eType']
        active = not (self.deactivated or self.hidden)

        if eType == "HOVERENTERED":
            self.status = "HOVERED"
            if active:
                self.audioManager.playAudioByCode('button_typeA_HOVERED_A')
                self.buttonSprite.image = self.images[self.status][0]
                self.textElement.editTextStyle('all', 'HOVERED')
                if self.hoverFunction: self.hoverFunction(self)

        elif eType == "HOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                self.buttonSprite.image = self.images[self.status][0]
                self.textElement.editTextStyle('all', 'DEFAULT')
                if self.hoverEscapeFunction: self.hoverEscapeFunction(self)

        elif eType == "DHOVERESCAPED":
            self.status = "DEFAULT"
            if active:
                self.buttonSprite.image = self.images[self.status][0]
                self.textElement.editTextStyle('all', 'DEFAULT')

        elif eType == "PRESSED":
            self.status = "PRESSED"
            if active:
                self.audioManager.playAudioByCode('button_typeA_PRESSED_A')
                self.buttonSprite.image = self.images[self.status][0]
                self.textElement.editTextStyle('all', 'PRESSED')
                if self.pressFunction: self.pressFunction(self)

        elif eType == "RELEASED":
            if self.status == "PRESSED":
                self.status = "HOVERED"
                if active:
                    self.audioManager.playAudioByCode('button_typeA_RELEASED_A')
                    self.buttonSprite.image = self.images[self.status][0]
                    self.textElement.editTextStyle('all', 'HOVERED')
                    if self.releaseFunction: self.releaseFunction(self)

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
        self.xPos = x; self.yPos = y
        self.buttonSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.buttonSprite.z)
        self.textElement.moveTo(x = self.xPos, y = self.yPos)
        self.inactiveMask.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.inactiveMask.z)
        self.hitBox.reposition(xPos = self.xPos, yPos = self.yPos)

    def resize(self, width, height):
        self.width = width; self.height = height
        self.textElement.changeSize(width = self.width, height = self.height)
        self.images['DEFAULT'] = self.imageManager.getImageByCode("button_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)
        self.images['HOVERED'] = self.imageManager.getImageByCode("button_typeA_"+self.style+"_HOVERED", self.width*self.scaler, self.height*self.scaler)
        self.images['PRESSED'] = self.imageManager.getImageByCode("button_typeA_"+self.style+"_PRESSED", self.width*self.scaler, self.height*self.scaler)
        self.images['INACTIVEMASK'] = self.imageManager.getImageByCode("button_typeA_"+self.style+"_INACTIVEMASK", self.width*self.scaler, self.height*self.scaler)
        self.buttonSprite.image = self.images[self.status][0]
        self.inactiveMask.image = self.images['INACTIVEMASK'][0]
        self.hitBox.resize(width = self.width, height = self.height)

    def activate(self):
        if (self.hidden == False):
            self.inactiveMask.visible = False
            self.buttonSprite.image = self.images[self.status][0]
            self.textElement.editTextStyle('all', self.status)
        self.deactivated = False

    def deactivate(self):
        if (self.hidden == False):
            self.inactiveMask.visible = True
            self.textElement.editTextStyle('all', 'INACTIVE')
        self.deactivated = True

    def updateText(self, text): 
        self.text = text
        self.textElement.setText(self.visualManager.extractText(self.text))
    
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return self.hitBox.isTouched(mouseX, mouseY)
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        #Get the updated image and textStyle from the managers
        self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
        self.images['HOVERED'] = self.imageManager.getImageByLoadIndex(self.images['HOVERED'][1])
        self.images['PRESSED'] = self.imageManager.getImageByLoadIndex(self.images['PRESSED'][1])
        self.effectiveTextStyle = self.visualManager.getTextStyle('button_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        #Apply the updated image and textStyle
        self.buttonSprite.image = self.images[self.status][0]
        self.textElement.addTextStyle('HOVERED',  self.effectiveTextStyle['HOVERED'])
        self.textElement.addTextStyle('PRESSED',  self.effectiveTextStyle['PRESSED'])
        self.textElement.addTextStyle('INACTIVE', self.effectiveTextStyle['INACTIVE'])
        self.textElement.on_GUIThemeUpdate(newDefaultTextStyle = self.effectiveTextStyle['DEFAULT'])

    def on_LanguageUpdate(self, **kwargs):
        self.effectiveTextStyle = self.visualManager.getTextStyle('button_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        previousText = self.textElement.getText(); newText = self.visualManager.extractText(self.text)
        if (previousText == newText): self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'])
        else:                         self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'], newLanguageText = newText)
        
    def getGroupRequirement(): return 2
#GUIO - 'button_typeA' END ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
