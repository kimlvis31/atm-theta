from gui.go_base import text_control

import pyglet

#GUIO - 'passiveGraphics_wrapperTypeA' ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class passiveGraphics_wrapperTypeA:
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
        self.style = kwargs.get('style', 'styleA')
        self.text = kwargs.get('text', None); 
        self.fontSize = int(kwargs.get('fontSize', 100)*self.scaler)
        self.textStyle = kwargs.get('textStyle', 'default')
        self.effectiveTextStyle = self.visualManager.getTextStyle('wrapperBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
       
        #Wrapper Graphics
        self.outlineWidth = kwargs.get('outlineWidth', 3)
        self.cornerRadius = kwargs.get('cornerRadius', 20)
        
        self.textElement = text_control.textObject_SL(scaler = self.scaler, batch = self.batch, group = self.group_1, 
                                                                  text = self.visualManager.extractText(self.text), defaultTextStyle = self.effectiveTextStyle['DEFAULT'],
                                                                  xPos = self.xPos, yPos = self.yPos, width = self.width, height = self.height, showElementBox = False, anchor = 'N')

        self.images = {'DEFAULT': self.imageManager.getImageByCode("passiveGraphics_wrapperTypeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler, 
                                                                   objectSpecificCode = "{:d}_{:d}_{:d}_{:d}".format(self.outlineWidth, self.cornerRadius, int(self.textElement.getContentWidth()+10), round(self.textElement.getContentHeight()/2)))}
        self.graphicsSprite = pyglet.sprite.Sprite(x = self.xPos * self.scaler, y = self.yPos * self.scaler, img = self.images['DEFAULT'][0], batch = self.batch, group = self.group_0)

        self.hidden = False

    def process(self, t_elapsed_ns): pass
    def handleMouseEvent(self, event): pass
    def handleKeyEvent(self, event): pass

    def show(self):
        self.hidden = False
        self.textElement.show()
        self.graphicsSprite.visible = True

    def hide(self):
        self.hidden = True
        self.textElement.hide()
        self.graphicsSprite.visible = False

    def moveTo(self, x, y):
        self.xPos = x; self.yPos = y;
        self.textElement.moveTo(x = self.xPos, y = self.yPos)
        self.graphicsSprite.position = (self.xPos*self.scaler, self.yPos*self.scaler, self.graphicsSprite.z)

    def resize(self, width, height):
        self.width = width; self.height = height
        self.textElement.changeSize(width = self.width, height = self.height)
        self.images['DEFAULT'] = self.imageManager.getImageByCode("passiveGraphics_wrapperTypeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler, 
                                                                   objectSpecificCode = "{:d}_{:d}_{:d}_{:d}".format(self.outlineWidth, self.cornerRadius, int(self.textElement.getContentWidth()+10), round(self.textElement.getContentHeight()/2)))
        self.graphicsSprite.image = self.images['DEFAULT'][0]
        
    def setName(self, name): self.name = name
    def getName(self): return self.name
    def isTouched(self, mouseX, mouseY): return False
    def isHidden(self): return self.hidden

    def on_GUIThemeUpdate(self, **kwargs):
        #Get the updated image and textStyle from the managers
        self.images['DEFAULT'] = self.imageManager.getImageByLoadIndex(self.images['DEFAULT'][1])
        self.effectiveTextStyle = self.visualManager.getTextStyle('wrapperBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        #Apply the updated image and textStyle
        self.graphicsSprite.image = self.images['DEFAULT'][0]
        self.textElement.on_GUIThemeUpdate(newDefaultTextStyle = self.effectiveTextStyle['DEFAULT'])
    def on_LanguageUpdate(self, **kwargs):
        self.effectiveTextStyle = self.visualManager.getTextStyle('wrapperBox_'+self.textStyle)
        for styleMode in self.effectiveTextStyle.keys(): self.effectiveTextStyle[styleMode]['font_size'] = self.fontSize
        previousText = self.textElement.text; newText = self.visualManager.extractText(self.text)
        if (previousText == newText): self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'])
        else:                         self.textElement.on_LanguageUpdate(newLanguageFont = kwargs['newLanguageFont'], newLanguageText = newText)
        self.images['DEFAULT'] = self.imageManager.getImageByCode("passiveGraphics_wrapperTypeA_"+self.style+"_DEFAULT", self.width*self.scaler, self.height*self.scaler, 
                                                                objectSpecificCode = "{:d}_{:d}_{:d}_{:d}".format(self.outlineWidth, self.cornerRadius, int(self.textElement.getContentWidth()+10), round(self.textElement.getContentHeight()/2)),
                                                                reloadIndex = self.images['DEFAULT'][1])
        self.graphicsSprite.image = self.images['DEFAULT'][0]
        
    def getGroupRequirement(): return 1
#GUIO - 'passiveGraphics_wrapperTypeA' END --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
