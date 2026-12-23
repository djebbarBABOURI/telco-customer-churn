from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
NetOption = Literal["Yes", "No", "No internet service"]
INTERNET_OPTIONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies"]


class Client(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"]
    SeniorCitizen: YesNo
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Ancienneté en mois")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: NetOption
    OnlineBackup: NetOption
    DeviceProtection: NetOption
    TechSupport: NetOption
    StreamingTV: NetOption
    StreamingMovies: NetOption
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(gt=0, le=1000)
    TotalCharges: Optional[float] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_services(self):
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("MultipleLines est incohérent avec PhoneService")
        no_net = self.InternetService == "No"
        for name in INTERNET_OPTIONS:
            if no_net != (getattr(self, name) == "No internet service"):
                raise ValueError(f"{name} est incohérent avec InternetService")
        return self


class Prediction(BaseModel):
    probabilite: float
    seuil: float
    a_risque: bool