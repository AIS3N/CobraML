from django import forms
from django.forms import ModelForm
from .models import ModelX, ModelXReg

class PlayerStatsForm(forms.Form):
    model = forms.ModelChoiceField(queryset=ModelX.objects.all())
    name = forms.CharField(label='Players\'s name', max_length=100)
    game = forms.FloatField()
    pts = forms.FloatField()
    ast = forms.FloatField()
    reb = forms.FloatField()
    stl = forms.FloatField()
    blk = forms.FloatField()
    tov = forms.FloatField()
    fgp = forms.FloatField()

class PlayerStatsRegForm(forms.Form):
    model = forms.ModelChoiceField(queryset=ModelXReg.objects.all())
    name = forms.CharField(label='Players\'s name', max_length=100)
    pts = forms.FloatField()
    ast = forms.FloatField()
    reb = forms.FloatField()
    stl = forms.FloatField()
    blk = forms.FloatField()
    tov = forms.FloatField()
    fgp = forms.FloatField()

class PlayerPotentialForm(forms.Form):
    model_classification = forms.ModelChoiceField(queryset=ModelX.objects.all())
    model_regression = forms.ModelChoiceField(queryset=ModelXReg.objects.all())
    name = forms.CharField(label='Players\'s name', max_length=100)
    pts = forms.FloatField()
    ast = forms.FloatField()
    reb = forms.FloatField()
    stl = forms.FloatField()
    blk = forms.FloatField()
    tov = forms.FloatField()
    fgp = forms.FloatField()

class ModelXForm(forms.Form):
    name = forms.CharField(max_length=100)
    inputs = forms.IntegerField(required=True, min_value=8)
    layers = forms.IntegerField(required=True, min_value=1)
    neurons = forms.IntegerField(required=True, min_value=1)
    iterations = forms.IntegerField(required=True, min_value=1)
    taux_app = forms.FloatField(required=True)
    #dataset = forms.FileField(required=False)

class ModelXRegForm(forms.Form):
    name = forms.CharField(max_length=100)
    inputs = forms.IntegerField(required=True, min_value=7)
    layers = forms.IntegerField(required=True, min_value=1)
    neurons = forms.IntegerField(required=True, min_value=1)
    iterations = forms.IntegerField(required=True, min_value=1)
    taux_app = forms.FloatField(required=True)
    #dataset = forms.FileField(required=False)
