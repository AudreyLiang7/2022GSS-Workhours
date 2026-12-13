# Predictor exploration extends the original geographical application.
all_workers <- read.csv('../data/analysis_2022.csv')
comparison <- read.csv('../results/tables/work_status_model_comparison.csv')
age_mean <- mean(all_workers$age[all_workers$split=='train'])
model_data <- function(z) {
  z$autonomy <- factor(z$autonomy,levels=1:4)
  z$job_satisfaction <- factor(z$job_satisfaction,levels=1:4)
  z$age_centered <- z$age-age_mean
  z$part_time <- as.numeric(z$wrkstat==2)
  z
}
training <- model_data(all_workers[all_workers$split=='train',])
original_model <- lm(hours_last_week ~ autonomy*job_satisfaction + age_centered + I(age_centered^2) + education_years,data=training)
status_model <- update(original_model,. ~ . + part_time)
predictor_labels <- c(age='Age (years)',education_years='Education (years)',autonomy='Autonomy code (1 most; 4 least)',job_satisfaction='Job satisfaction code (1 most; 4 least)')
explorer_ui <- tagList(hr(),h3('Explore predictors and individual work hours'),
  fluidRow(column(3,
    checkboxInput('include_status','Include full-time / part-time status',TRUE),
    radioButtons('view','Lower plot',choices=c('Predictor and adjusted curve'='predictor','Predicted versus observed'='prediction')),
    selectInput('predictor','Horizontal axis',choices=setNames(names(predictor_labels),predictor_labels),selected='age'),
    p('Set the other characteristics below for the orange curve. The horizontal-axis variable varies across its range.'),
    sliderInput('age','Age',min=18,max=89,value=44,step=1),
    sliderInput('education','Education (years)',min=0,max=20,value=14,step=1),
    selectInput('autonomy','Autonomy',choices=c('1: Most autonomy'=1,'2'=2,'3'=3,'4: Least autonomy'=4)),
    selectInput('satisfaction','Job satisfaction',choices=c('1: Very satisfied'=1,'2: Moderately satisfied'=2,'3: A little dissatisfied'=3,'4: Very dissatisfied'=4)),
    conditionalPanel('input.include_status',selectInput('work_status','Work status for curve',choices=c('Full time'=1,'Part time'=2))),
    selectInput('dot_color','Individual dot color',choices=c('Blue'='#176c91','Purple'='#7752a3','Teal'='#16857e','Charcoal'='#444444')),
    sliderInput('dot_alpha','Individual dot opacity',min=.05,max=1,value=.30,step=.05)),
    column(9,plotOutput('workers',height='550px'),strong(textOutput('model_summary')),
      p('Dots show held-out workers in the selected region. The orange curve shows fitted hours at the sidebar settings. Settings change the curve, not the workers. Category dots have small horizontal jitter to reveal overlap.'),
      p('Models use the same 1,395 training workers and 349 test workers. The work-status extension is exploratory on the existing test split. Work status and hours were measured together. Curves describe adjusted associations; changing a setting does not establish a causal effect.'))))
explorer_server <- function(input,output,session,selected_workers,selected_region) {
  selected_model <- reactive(if(isTRUE(input$include_status)) status_model else original_model)
  scenario <- reactive({
    req(input$predictor,input$age,input$education,input$autonomy,input$satisfaction,input$work_status)
    variable <- input$predictor
    grid <- if(variable %in% c('autonomy','job_satisfaction')) 1:4 else seq(min(training[[variable]]),max(training[[variable]]),length.out=120)
    z <- data.frame(age=rep(input$age,length(grid)),education_years=input$education,autonomy=as.integer(input$autonomy),job_satisfaction=as.integer(input$satisfaction),wrkstat=as.integer(input$work_status))
    z[[variable]] <- grid
    z$fitted_hours <- as.numeric(predict(selected_model(),newdata=model_data(z)))
    z
  })
  output$model_summary <- renderText({
    m <- comparison[if(isTRUE(input$include_status)) 2 else 1,]
    sprintf('%s: overall held-out R-squared = %.3f; RMSE = %.2f hours; MAE = %.2f hours (n = %d).',m$Model,m$R_squared,m$RMSE,m$MAE,m$test_n)
  })
  output$workers <- renderPlot({
    req(input$view,input$dot_color,input$dot_alpha)
    z <- selected_workers();color <- adjustcolor(input$dot_color,alpha.f=input$dot_alpha)
    if(input$view=='prediction') {
      pp <- as.numeric(predict(selected_model(),newdata=model_data(z)))
      plot(pp,z$hours_last_week,xlim=c(0,90),ylim=c(0,90),asp=1,pch=ifelse(z$wrkstat==1,16,17),col=color,xlab='Predicted hours',ylab='Observed hours last week',main=paste(labels[selected_region()],'- held-out workers'))
      abline(0,1,lty=2,col='grey50')
      legend('topleft',c('Full time','Part time'),pch=c(16,17),col=input$dot_color,bty='n')
    } else {
      sc <- scenario();variable <- input$predictor;xx <- z[[variable]]
      categorical <- variable %in% c('autonomy','job_satisfaction')
      if(categorical) xx <- xx+((seq_along(xx)*.61803398875)%%1-.5)*.28
      plot(xx,z$hours_last_week,col=color,pch=16,ylim=range(c(0,90,sc$fitted_hours)),xlim=if(categorical) c(.7,4.3) else range(training[[variable]]),xlab=predictor_labels[[variable]],ylab='Hours worked last week',main=paste(labels[selected_region()],'-',predictor_labels[[variable]]),xaxt=if(categorical) 'n' else 's')
      if(categorical) axis(1,at=1:4)
      lines(sc[[variable]],sc$fitted_hours,col='#c15d24',lwd=3,type=if(categorical) 'b' else 'l',pch=18)
      legend('topleft',c('Observed test worker','Adjusted fitted hours'),pch=c(16,18),col=c(input$dot_color,'#c15d24'),bty='n')
    }
  })
  list(scenario=scenario,selected_model=selected_model)
}
