from django.db import models
from django.contrib.postgres.fields import ArrayField

class ModelX(models.Model):
    name = models.CharField(max_length=100)
    inputs = models.IntegerField(default=8)
    layers = models.IntegerField(default=2)
    neurons = models.IntegerField(default=2)
    iterations = models.IntegerField(default=1000)
    taux_app = models.FloatField(default=0.001)
    img = models.CharField(max_length=1000, default="none.png")
    accuracy = models.FloatField(default=0)
    divergence = models.FloatField(default=0)
    #dataset = models.FileField()
    #weights = ArrayField(models.IntegerField(), null=True)

    def __str__ (self):
        return '<Model %s / Accuracy : %f %% / Divergence : %d>' % (self.name, self.accuracy, self.divergence)

class ModelXReg(models.Model):
    name = models.CharField(max_length=100)
    inputs = models.IntegerField(default=7)
    layers = models.IntegerField(default=2)
    neurons = models.IntegerField(default=2)
    iterations = models.IntegerField(default=1000)
    taux_app = models.FloatField(default=0.001)
    img = models.CharField(max_length=1000, default="none.png")
    accuracy = models.FloatField(default=0)
    #dataset = models.FileField()
    #weights = ArrayField(models.IntegerField(), null=True)

    def __str__ (self):
        return '<Model %s / Accuracy : %d %%>' % (self.name, self.accuracy)

class Weight(models.Model):
    value = models.FloatField()
    model = models.ForeignKey(ModelX, on_delete=models.CASCADE)

class WeightReg(models.Model):
    value = models.FloatField()
    model = models.ForeignKey(ModelXReg, on_delete=models.CASCADE)
