from gui.go_base import text_control

import pyglet

#GUIO - 'textBox_typeA' ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class textBox_typeA:
    def __init__(self, **kwargs):
        #Default Graphics Parameters
        self.scaler = kwargs['scaler']; self.batch = kwargs['batch']
        
        groupOrder = kwargs.get('groupOrder', None)
        if (groupOrder == None):
            self.group_0 = kwargs['group_0']
            self.group_1 = kwargs['group_1']
            self.groupOrder = self.group_0.order
        else:
            self.groupOrder = groupOrder
            self.group_0 = pyglet.graphics.Group(order = self.groupOrder)
            self.group_1 = pyglet.graphics.Group(order = self.groupOrder+1)

        self.imageManager  = kwargs['imageManager']
        self.audioManager  = kwargs['audioManager']
        self.visualManager = kwargs['visualManager']
        
        self.name = kwargs.get('name', None)
        self.xPos = kwargs.get('xPos', 0); self.yPos = kwargs.get('yPos', 0)
        self.width = kwargs.get('width', 0); self.height = kwargs.get('height', 0)
        self.align = kwargs.get('horizontal', 0);
        self.style = kwargs.get('style', None)

        self.text = kwargs.get('text', None)
        self.fontSize = int(kwargs.get('fontSize', 100)*self.scaler)
        self.textStyle = kwargs.get('textStyle', 'default')
        self.effectiveTextStyle = self.visualManager.getTextStyle('textBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        self.textAnchor = kwargs.get('anchor', 'CENTER')

        #Functional Object Parameters
        if (self.style != None):
            self.images = {'DEFAULT': self.imageManager.getImageByCode("textBox_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)}
            self.textBoxSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0], batch = self.batch, group = self.group_0)
            
        #Text Control
        self.textElement = text_control.textObject_SL_I(scaler = self.scaler, batch = self.batch, group = self.group_1, 
                                                                  text = self.visualManager.extractText(self.text), defaultTextStyle = self.effectiveTextStyle['DEFAULT'], auxillaryTextStyles = self.effectiveTextStyle,
                                                                  xPos = self.xPos, yPos = self.yPos, width = self.width, height = self.height, showElementBox = False, anchor = self.textAnchor)
        
        self.textInteractable = kwargs.get('textInteractable', True)
        self.hidden = False

    def process(self, t_elapsed_ns): pass

    def handleMouseEvent(self, event):
        if (self.textInteractable == True): self.textElement.handleMouseEvent(event)

    def handleKeyEvent(self, event):
        if (self.textInteractable == True): self.textElement.handleKeyEvent(event)

    def show(self):
        self.hidden = False
        if (self.style != None): self.textBoxSprite.visible = True
        self.textElement.show()

    def hide(self):
        self.hidden = True
        if (self.style != None): self.textBoxSprite.visible = False
        self.textElement.hide()

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y;
        self.textElement.moveTo(x = self.xPos, y = self.yPos)
        if (self.style != None): self.textBoxSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.textBoxSprite.z)

    def resize(self, width, height):
        self.width = width; self.height = height
        self.textElement.changeSize(width = self.width, height = self.height)
        if (self.style != None):
            self.images['DEFAULT'] = self.imageManager.getImageByCode("textBox_typeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler)
            self.textBoxSprite.image = self.images['DEFAULT'][0]
        
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return self.textElement.isTouched(mouseX, mouseY)
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        #Get the updated image and textStyle from the managers
        if (self.style != None): self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
        self.effectiveTextStyle = self.visualManager.getTextStyle('textBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        #Apply the updated image and textStyle
        if (self.style != None): self.textBoxSprite.image = self.images['DEFAULT'][0]
        self.textElement.on_GUIThemeUpdate(newDefaultTextStyle = self.effectiveTextStyle['DEFAULT'], auxillaryTextStyles = self.effectiveTextStyle)
    def on_LanguageUpdate(self, **kwargs):
        self.effectiveTextStyle = self.visualManager.getTextStyle('textBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        previousText = self.textElement.getText(); newText = self.visualManager.extractText(self.text)
        if (previousText == newText): self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'])
        else:                         self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'], newLanguageText = newText)

    def updateText(self, text, textStyle = 'DEFAULT'):
        self.text = text
        self.textElement.setText(self.visualManager.extractText(self.text), textStyle)
        
    def getGroupRequirement(): return 1
#GUIO - 'textBox_typeA' END -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
