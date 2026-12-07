
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

import models
import schemas
from database import get_db

router = APIRouter(
    prefix="/finance",
    tags=["Finance"]
)


# Create Finance Transaction
@router.post("/", response_model=schemas.FinanceResponse)
def create_transaction(
    transaction: schemas.FinanceCreate,
    db: Session = Depends(get_db)
):
    new_transaction = models.FinanceTransaction(
        **transaction.model_dump()
    )

    db.add(new_transaction)
    db.commit()
    db.refresh(new_transaction)

    return new_transaction


# Get All Finance Transactions
@router.get("/", response_model=list[schemas.FinanceResponse])
def get_transactions(db: Session = Depends(get_db)):
    transactions = db.query(models.FinanceTransaction).all()
    return transactions


# Get Transaction By ID
@router.get("/{transaction_id}", response_model=schemas.FinanceResponse)
def get_transaction(
    transaction_id: int,
    db: Session = Depends(get_db)
):
    transaction = db.query(models.FinanceTransaction).filter(
        models.FinanceTransaction.id == transaction_id
    ).first()

    if transaction is None:
        raise HTTPException(
            status_code=404,
            detail="Transaction not found"
        )

    return transaction


# Delete Finance Transaction
@router.delete("/{transaction_id}")
def delete_transaction(
    transaction_id: int,
    db: Session = Depends(get_db)
):
    transaction = db.query(models.FinanceTransaction).filter(
        models.FinanceTransaction.id == transaction_id
    ).first()

    if transaction is None:
        raise HTTPException(
            status_code=404,
            detail="Transaction not found"
        )

    db.delete(transaction)
    db.commit()

    return {"message": "Transaction deleted successfully"}
