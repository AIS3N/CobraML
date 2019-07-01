from django import forms
from django.forms import ModelForm
from .models import ModelX

class PlayerStatsForm(forms.Form):
    name = forms.CharField(label='Players\'s name', max_length=100)
    game = forms.IntegerField()
    pts = forms.IntegerField()
    ast = forms.IntegerField()
    reb = forms.IntegerField()
    stl = forms.IntegerField()
    blk = forms.IntegerField()
    tov = forms.IntegerField()
    fgp = forms.IntegerField()

class ModelXForm(forms.Form):
    name = forms.CharField(max_length=100)
    layers = forms.IntegerField(required=False)
    neurons = forms.IntegerField(required=False)
    dataset = forms.FileField(required=False)
