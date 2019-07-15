from django.http import HttpResponse
from django.template import loader
from .forms import *
from .models import *
import numpy as np
from .mlp import trainMLP, predictMLP, trainRegressionMLP, predictRegressionMLP
from .mlpaccuracy import MLPAccuracy
from django.shortcuts import redirect

def index(request):
    template = loader.get_template('web/index.html')
    form = PlayerStatsForm()
    if request.method == 'POST':
        form = PlayerStatsForm(request.POST)
        print("post")
        if form.is_valid():
            print("form valid")
            Model = form.cleaned_data["model"]
            g = form.cleaned_data["game"]
            pts = form.cleaned_data["pts"]
            ast = form.cleaned_data["ast"]
            reb = form.cleaned_data["reb"]
            stl = form.cleaned_data["stl"]
            blk = form.cleaned_data["blk"]
            tov = form.cleaned_data["tov"]
            fg = form.cleaned_data["fgp"]

            W = Weight.objects.filter(model=Model)
            w_list = [item.value for item in W]
            PlayerData = [fg, reb, ast, stl, blk, tov, pts]
            ModelCarac = [Model.inputs, Model.neurons, Model.layers, 5]
            #print(PlayerData)
            res = predictMLP(w_list, PlayerData, ModelCarac)
            print(res)

    context = {
        'form': form
    }
    return HttpResponse(template.render(context, request))

def nba_classification(request):
    template = loader.get_template('web/nba_classification.html')
    form = PlayerStatsForm()
    if request.method == 'POST':
        form = PlayerStatsForm(request.POST)
        print("post")
        if form.is_valid():
            print("form valid")
            Model = form.cleaned_data["model"]
            g = form.cleaned_data["game"]
            pts = form.cleaned_data["pts"]
            ast = form.cleaned_data["ast"]
            reb = form.cleaned_data["reb"]
            stl = form.cleaned_data["stl"]
            blk = form.cleaned_data["blk"]
            tov = form.cleaned_data["tov"]
            fg = form.cleaned_data["fgp"]

            W = Weight.objects.filter(model=Model)
            w_list = [item.value for item in W]
            PlayerData = [g, fg, reb, ast, stl, blk, tov, pts]
            ModelCarac = [Model.inputs, Model.neurons, Model.layers, 5]
            #print(PlayerData)
            res = predictMLP(w_list, PlayerData, ModelCarac)
            print(res)

    context = {
        'form': form
    }
    return HttpResponse(template.render(context, request))

def ncaa_regression(request):
    template = loader.get_template('web/ncaa_regression.html')
    form = PlayerStatsRegForm()
    res = []
    if request.method == 'POST':
        form = PlayerStatsRegForm(request.POST)
        print("post")
        if form.is_valid():
            print("form valid")
            Model = form.cleaned_data["model"]
            name = form.cleaned_data["name"]
            pts = form.cleaned_data["pts"]
            ast = form.cleaned_data["ast"]
            reb = form.cleaned_data["reb"]
            stl = form.cleaned_data["stl"]
            blk = form.cleaned_data["blk"]
            tov = form.cleaned_data["tov"]
            fg = form.cleaned_data["fgp"]

            W = WeightReg.objects.filter(model=Model)
            w_list = [item.value for item in W]
            PlayerData = [fg, reb, ast, stl, blk, tov, pts]
            ModelCarac = [Model.inputs, Model.neurons, Model.layers, 7]
            print(ModelCarac)
            #print(PlayerData)
            res.append(name)
            res.append(predictRegressionMLP(w_list, PlayerData, ModelCarac))
            print(res)

    context = {
        'form': form,
        'res' : res
    }
    return HttpResponse(template.render(context, request))

def dataset(request):
    template = loader.get_template('web/dataset.html')
    models = ModelX.objects.all()
    #weights = Weight.objects.all()
    if request.method == 'POST':
        # create a form instance and populate it with data from the request:
        form = ModelXForm(request.POST)
        # check whether it's valid:
        if form.is_valid():
            print("Saving model")
            inputs = form.cleaned_data['inputs']
            name = form.cleaned_data['name']
            layers = form.cleaned_data['layers']
            neurons = form.cleaned_data['neurons']
            iterations = form.cleaned_data['iterations']
            taux_app = form.cleaned_data['taux_app']
            img = "./web/templates/images/"+name+".png"
            #dataset = form.cleaned_data['dataset']
            #print(dataset)
            print("call dataset")
            w, divergence = trainMLP(inputs, layers, neurons, iterations, taux_app)
            accuracy = MLPAccuracy(name)
            print(w)
            m = ModelX(name=name, inputs=inputs, layers=layers, neurons=neurons, iterations=iterations, taux_app=taux_app, img=img, accuracy=accuracy, divergence=divergence)
            m.save()
            for item in w:
                w = Weight(value=item, model=m)
                w.save()

            context = {
                'success': True,
                'form' : ModelXForm(),
                'models' : models,
                # 'weights' : weights
            }
            return HttpResponse(template.render(context, request))

    # if a GET (or any other method) we'll create a blank form
    else:
        form = ModelXForm()
    context = {
        'form': form,
        'models' : models,
        # 'weights' : weights
    }
    return HttpResponse(template.render(context, request))

def model_regression(request):
    template = loader.get_template('web/model_regression.html')
    models = ModelXReg.objects.all()
    #weights = WeightReg.objects.all()
    if request.method == 'POST':
        # create a form instance and populate it with data from the request:
        form = ModelXRegForm(request.POST)
        # check whether it's valid:
        if form.is_valid():
            print("Saving model")
            inputs = form.cleaned_data['inputs']
            name = form.cleaned_data['name']
            layers = form.cleaned_data['layers']
            neurons = form.cleaned_data['neurons']
            iterations = form.cleaned_data['iterations']
            taux_app = form.cleaned_data['taux_app']
            img = "./static/models/"+name+".png"
            #dataset = form.cleaned_data['dataset']
            #print(dataset)
            print("call dataset")
            w = trainRegressionMLP(inputs, layers, neurons, iterations, taux_app)
            accuracy = MLPAccuracy(name)
            print(w)
            m = ModelXReg(name=name, inputs=inputs, layers=layers, neurons=neurons, iterations=iterations, taux_app=taux_app, img=img, accuracy=accuracy)
            m.save()
            for item in w:
                w = WeightReg(value=item, model=m)
                w.save()

            context = {
                'success': True,
                'form' : ModelXRegForm(),
                'models' : models,
                # 'weights' : weights
            }
            return HttpResponse(template.render(context, request))

    # if a GET (or any other method) we'll create a blank form
    else:
        form = ModelXRegForm()
    context = {
        'form': form,
        'models' : models,
        # 'weights' : weights
    }
    return HttpResponse(template.render(context, request))

def delete_model(request, id):
    ModelX.objects.get(pk=id).delete()
    return redirect('dataset')

def upload_csv(request):
	data = {}
	if "GET" == request.method:
		return render(request, "web/dataset.html", data)
    # if not GET, then proceed
	try:
		csv_file = request.FILES["csv_file"]
		if not csv_file.name.endswith('.csv'):
			messages.error(request,'File is not CSV type')
			return HttpResponseRedirect(reverse("web:upload_csv"))
        #if file is too large, return
		if csv_file.multiple_chunks():
			messages.error(request,"Uploaded file is too big (%.2f MB)." % (csv_file.size/(1000*1000),))
			return HttpResponseRedirect(reverse("web:upload_csv"))

		file_data = csv_file.read().decode("utf-8")

		lines = file_data.split("\n")
		#loop over the lines and save them in db. If error , store as string and then display
		for line in lines:
			fields = line.split(",")
			data_dict = {}
			data_dict["name"] = fields[0]
			data_dict["start_date_time"] = fields[1]
			data_dict["end_date_time"] = fields[2]
			data_dict["notes"] = fields[3]
			try:
				form = EventsForm(data_dict)
				if form.is_valid():
					form.save()
				else:
					logging.getLogger("error_logger").error(form.errors.as_json())
			except Exception as e:
				logging.getLogger("error_logger").error(repr(e))
				pass

	except Exception as e:
		logging.getLogger("error_logger").error("Unable to upload file. "+repr(e))
		messages.error(request,"Unable to upload file. "+repr(e))

	return HttpResponseRedirect(reverse("web:upload_csv"))
